import logging
import torch
import torch.nn.functional as F
from dataset import *
from dataset import *
from unet import *
from visualize import *
from resnet import *
import torchvision.transforms as T
from reconstruction import *
from spatial_attention import SpatialAttentionHead
from denoise_attention import DenoiseStepAttention
from synthetic_anomaly import SyntheticAnomalyGenerator

os.environ['CUDA_VISIBLE_DEVICES'] = "0,1,2"

# ---- channel counts for supported backbones ----
_BACKBONE_CHANNELS = {
    'wide_resnet50_2':  [256, 512, 1024],
    'wide_resnet101_2': [256, 512, 1024],
    'resnet50':         [256, 512, 1024],
}


def loss_fucntion(a, b, c, d, config):
    cos_loss = torch.nn.CosineSimilarity()
    loss1 = 0
    loss2 = 0
    loss3 = 0
    for item in range(len(a)):
        loss1 += torch.mean(1-cos_loss(a[item].view(a[item].shape[0],-1),b[item].view(b[item].shape[0],-1))) 
        loss2 += torch.mean(1-cos_loss(b[item].view(b[item].shape[0],-1),c[item].view(c[item].shape[0],-1))) * config.model.DLlambda
        loss3 += torch.mean(1-cos_loss(a[item].view(a[item].shape[0],-1),d[item].view(d[item].shape[0],-1))) * config.model.DLlambda
    loss = loss1+loss2+loss3
    return loss


def _build_attention_head(config):
    """Create a SpatialAttentionHead matching the chosen backbone."""
    sa_cfg = config.model.get("spatial_attention", {})
    in_ch = _BACKBONE_CHANNELS.get(config.model.feature_extractor, [256, 512, 1024])
    mid = sa_cfg.get("mid_channels", 64)
    return SpatialAttentionHead(in_channels=in_ch, mid_channels=mid, out_size=config.data.image_size)


def _build_dsa_head(config):
    """Create a DenoiseStepAttention head matching the chosen backbone."""
    dsa_cfg = config.model.get("denoise_attention", {})
    in_ch = _BACKBONE_CHANNELS.get(config.model.feature_extractor, [256, 512, 1024])
    mid = dsa_cfg.get("mid_channels", 64)
    smooth = dsa_cfg.get("smooth_sigma", 4.0)
    local_k = dsa_cfg.get("local_pool_k", 7)
    return DenoiseStepAttention(in_channels=in_ch, mid_channels=mid,
                                out_size=config.data.image_size,
                                local_pool_k=local_k, smooth_sigma=smooth)


def domain_adaptation(unet, config, fine_tune):
    if config.model.feature_extractor == 'wide_resnet101_2':
        feature_extractor = wide_resnet101_2(pretrained=True)
        frozen_feature_extractor = wide_resnet101_2(pretrained=True)
    elif config.model.feature_extractor == 'wide_resnet50_2':
        feature_extractor = wide_resnet50_2(pretrained=True)
        frozen_feature_extractor = wide_resnet50_2(pretrained=True)
    elif config.model.feature_extractor == 'resnet50': 
        feature_extractor = resnet50(pretrained=True)
        frozen_feature_extractor = resnet50(pretrained=True)
    else:
        logging.warning("Feature extractor is not correctly selected, Default: wide_resnet101_2")
        feature_extractor = wide_resnet101_2(pretrained=True)
        frozen_feature_extractor = wide_resnet101_2(pretrained=True)

    feature_extractor.to(config.model.device)  
    frozen_feature_extractor.to(config.model.device)

    frozen_feature_extractor.eval()

    feature_extractor = torch.nn.DataParallel(feature_extractor)
    frozen_feature_extractor = torch.nn.DataParallel(frozen_feature_extractor)

    # --- Spatial attention head ---
    sa_enabled = config.model.get("spatial_attention", {}).get("enabled", False)
    attn_head = None
    if sa_enabled:
        attn_head = _build_attention_head(config)
        attn_head.to(config.model.device)
        attn_head = torch.nn.DataParallel(attn_head)

    # --- Denoise step attention head ---
    dsa_enabled = config.model.get("denoise_attention", {}).get("enabled", False)
    dsa_head = None
    if dsa_enabled:
        dsa_head = _build_dsa_head(config)
        dsa_head.to(config.model.device)
        dsa_head = torch.nn.DataParallel(dsa_head)

    train_dataset = Dataset_maker(
        root= config.data.data_dir,
        category= config.data.category,
        config = config,
        is_train=True,
    )
    trainloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.data.DA_batch_size,
        shuffle=True,
        num_workers=config.model.num_workers,
        drop_last=True,
    )   

    if fine_tune:      
        unet.eval()
        feature_extractor.train()

        transform = transforms.Compose([
                    transforms.Lambda(lambda t: (t + 1) / (2)),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                ])

        # Optimiser: include attn_head and dsa_head params if enabled
        optim_params = list(feature_extractor.parameters())
        if sa_enabled and attn_head is not None:
            attn_head.train()
            optim_params += list(attn_head.parameters())
        if dsa_enabled and dsa_head is not None:
            dsa_head.train()
            optim_params += list(dsa_head.parameters())

        optimizer = torch.optim.AdamW(optim_params, lr=1e-4)
        torch.save(frozen_feature_extractor.state_dict(), os.path.join(os.path.join(os.getcwd(), config.model.checkpoint_dir), config.data.category,f'feat0'))
        reconstruction = Reconstruction(unet, config)

        # --- Synthetic anomaly generator (shared by SA and DSA) ---
        syn_gen = None
        attn_loss_weight = 1.0
        focal_gamma = 2.0
        dsa_loss_weight = 1.0
        dsa_focal_gamma = 2.0
        if sa_enabled or dsa_enabled:
            # Use SA config for DTD dir, or DSA config as fallback
            sa_cfg = config.model.get("spatial_attention", {})
            dsa_cfg = config.model.get("denoise_attention", {})
            dtd_dir = sa_cfg.get("dtd_dir", dsa_cfg.get("dtd_dir", "datasets/dtd/images"))
            syn_gen = SyntheticAnomalyGenerator(dtd_dir, config.data.image_size, config)
            if sa_enabled:
                attn_loss_weight = sa_cfg.get("loss_weight", 1.0)
                focal_gamma = sa_cfg.get("focal_gamma", 2.0)
            if dsa_enabled:
                dsa_loss_weight = dsa_cfg.get("loss_weight", 1.0)
                dsa_focal_gamma = dsa_cfg.get("focal_gamma", 2.0)

        best_loss = float('inf')
        for epoch in range(config.model.DA_epochs):
            epoch_da_loss = 0.0
            epoch_attn_loss = 0.0
            epoch_dsa_loss = 0.0
            num_steps = 0
            for step, batch in enumerate(trainloader):
                half_batch_size = batch[0].shape[0]//2
                target = batch[0][:half_batch_size].to(config.model.device)  
                input = batch[0][half_batch_size:].to(config.model.device)   
                
                x0 = reconstruction(input, target, config.model.w_DA)[-1].to(config.model.device)
                x0_t = transform(x0)
                target_t = transform(target)

                reconst_fe = feature_extractor(x0_t)
                target_fe = feature_extractor(target_t)

                target_frozen_fe = frozen_feature_extractor(target_t)
                reconst_frozen_fe = frozen_feature_extractor(x0_t)

                da_loss = loss_fucntion(reconst_fe, target_fe, target_frozen_fe, reconst_frozen_fe, config)

                # --- Synthetic anomaly branch (shared by SA + DSA) ---
                sa_loss = torch.tensor(0.0, device=config.model.device)
                dsa_loss = torch.tensor(0.0, device=config.model.device)
                need_synth = (sa_enabled and syn_gen is not None and attn_head is not None) or \
                             (dsa_enabled and syn_gen is not None and dsa_head is not None)
                if need_synth:
                    # Generate synthetic anomalies from the *target* half
                    aug_imgs, gt_masks, has_anom = syn_gen.generate_batch(target)
                    # Reconstruct synthetic anomaly images
                    aug_x0 = reconstruction(aug_imgs, aug_imgs, config.model.w_DA)[-1].to(config.model.device)
                    aug_x0_t = transform(aug_x0)
                    aug_t = transform(aug_imgs)

                    aug_fe = feature_extractor(aug_t)
                    aug_recon_fe = feature_extractor(aug_x0_t)

                    gt_masks_resized = F.interpolate(gt_masks, size=config.data.image_size,
                                                     mode='bilinear', align_corners=True)

                    # Spatial attention loss (anomaly map weighting)
                    if sa_enabled and attn_head is not None:
                        feat_diffs = [torch.abs(a - b) for a, b in zip(aug_fe, aug_recon_fe)]
                        attn_pred = attn_head(feat_diffs)  # (B, 1, H, W)
                        sa_loss = _focal_bce(attn_pred, gt_masks_resized, gamma=focal_gamma)

                    # Denoise step attention loss (guide per-region denoising)
                    if dsa_enabled and dsa_head is not None:
                        dsa_pred = dsa_head(aug_fe, aug_recon_fe)  # (B, 1, H, W)
                        dsa_loss = _focal_bce(dsa_pred, gt_masks_resized,
                                             gamma=dsa_focal_gamma)

                loss = da_loss
                if sa_enabled:
                    loss = loss + attn_loss_weight * sa_loss
                if dsa_enabled:
                    loss = loss + dsa_loss_weight * dsa_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_da_loss += da_loss.item()
                epoch_attn_loss += sa_loss.item() if sa_enabled else 0.0
                epoch_dsa_loss += dsa_loss.item() if dsa_enabled else 0.0
                num_steps += 1

            avg_da = epoch_da_loss / max(num_steps, 1)
            avg_attn = epoch_attn_loss / max(num_steps, 1)
            avg_dsa = epoch_dsa_loss / max(num_steps, 1)
            parts = [f"DA: {avg_da:.4f}"]
            if sa_enabled:
                parts.append(f"SA: {avg_attn:.4f}")
            if dsa_enabled:
                parts.append(f"DSA: {avg_dsa:.4f}")
            print(f"Epoch {epoch+1} | {' | '.join(parts)}")

            total_loss = avg_da
            if sa_enabled:
                total_loss += attn_loss_weight * avg_attn
            if dsa_enabled:
                total_loss += dsa_loss_weight * avg_dsa
            if total_loss < best_loss:
                best_loss = total_loss
                save_dir = os.path.join(os.getcwd(), config.model.checkpoint_dir, config.data.category)
                torch.save(
                    feature_extractor.state_dict(),
                    os.path.join(save_dir, 'best_feat')
                )
                if sa_enabled and attn_head is not None:
                    torch.save(
                        attn_head.state_dict(),
                        os.path.join(save_dir, 'best_attn_head')
                    )
                if dsa_enabled and dsa_head is not None:
                    torch.save(
                        dsa_head.state_dict(),
                        os.path.join(save_dir, 'best_dsa_head')
                    )
                print(f"Save best at epoch {epoch+1} with loss {best_loss:.6f}")

        # --- DA validation: visualize synthetic anomaly pipeline ---
        da_val_cfg = config.model.get("da_validation", {})
        if da_val_cfg.get("enabled", False):
            print("\n=== DA Validation: Synthetic Anomaly Test ===")
            _da_validation(feature_extractor, attn_head, dsa_head,
                           reconstruction, syn_gen, trainloader,
                           config, transform,
                           sa_enabled, dsa_enabled,
                           num_samples=da_val_cfg.get("num_samples", 8))
    else:
        chp_dir = os.path.join(os.getcwd(), config.model.checkpoint_dir, config.data.category)
        checkpoint = torch.load(os.path.join(chp_dir, f'{config.model.DA_chp}'))
        feature_extractor.load_state_dict(checkpoint)

        if sa_enabled and attn_head is not None:
            attn_chp = os.path.join(chp_dir, 'best_attn_head')
            if os.path.exists(attn_chp):
                attn_head.load_state_dict(torch.load(attn_chp))
                print("Loaded spatial attention head checkpoint.")
            else:
                logging.warning("Spatial attention enabled but no checkpoint found; using random init.")

        if dsa_enabled and dsa_head is not None:
            dsa_chp = os.path.join(chp_dir, 'best_dsa_head')
            if os.path.exists(dsa_chp):
                dsa_head.load_state_dict(torch.load(dsa_chp))
                print("Loaded denoise step attention head checkpoint.")
            else:
                logging.warning("Denoise attention enabled but no checkpoint found; using random init.")

    # Return all components: always (FE, attn_head|None, dsa_head|None) when any module enabled
    if sa_enabled or dsa_enabled:
        return (feature_extractor,
                attn_head if sa_enabled else None,
                dsa_head if dsa_enabled else None)
    return feature_extractor


def _focal_bce(pred, target, gamma=2.0):
    """Focal binary cross-entropy loss for class-imbalanced mask prediction."""
    bce = F.binary_cross_entropy(pred, target, reduction='none')
    pt = torch.where(target > 0.5, pred, 1 - pred)
    focal_weight = (1 - pt) ** gamma
    return (focal_weight * bce).mean()


def _da_validation(feature_extractor, attn_head, dsa_head,
                   reconstruction, syn_gen, trainloader,
                   config, transform, sa_enabled, dsa_enabled,
                   num_samples=8):
    """Run a quick visual validation after DA training.

    Generates synthetic anomalies on training images, runs the full
    reconstruction + anomaly map pipeline, and saves a multi-panel
    visualization to ``results/da_validation/``.
    """
    import matplotlib.pyplot as plt
    from anomaly_map import heat_map

    feature_extractor.eval()
    if attn_head is not None:
        attn_head.eval()
    if dsa_head is not None:
        dsa_head.eval()

    out_dir = os.path.join('results', 'da_validation')
    os.makedirs(out_dir, exist_ok=True)

    collected = 0
    with torch.no_grad():
        for batch in trainloader:
            images = batch[0].to(config.model.device)
            if syn_gen is None:
                break
            aug_imgs, gt_masks, has_anom = syn_gen.generate_batch(images)

            # Reconstruct
            x0 = reconstruction(aug_imgs, aug_imgs, config.model.w)[-1]

            # Anomaly map (uses existing spatial attention if enabled)
            anomaly_map = heat_map(x0, aug_imgs, feature_extractor,
                                   config, attn_head=attn_head)

            # DSA score map (if enabled)
            dsa_score = None
            if dsa_enabled and dsa_head is not None:
                feat_orig_t = transform(aug_imgs)
                feat_recon_t = transform(x0)
                fo = feature_extractor(feat_orig_t)
                fr = feature_extractor(feat_recon_t)
                dsa_score = dsa_head(fo, fr)  # (B, 1, H, W)

            # Save per-image panels
            for i in range(images.shape[0]):
                if collected >= num_samples:
                    break
                _save_validation_panel(
                    orig=images[i], aug=aug_imgs[i], recon=x0[i],
                    gt_mask=gt_masks[i], anomaly=anomaly_map[i],
                    dsa_score=dsa_score[i] if dsa_score is not None else None,
                    save_path=os.path.join(out_dir, f'sample_{collected}.png'),
                )
                collected += 1
            if collected >= num_samples:
                break

    print(f"DA validation: saved {collected} samples to {out_dir}/")
    # Restore training mode
    feature_extractor.train()
    if attn_head is not None:
        attn_head.train()
    if dsa_head is not None:
        dsa_head.train()


def _save_validation_panel(orig, aug, recon, gt_mask, anomaly,
                           dsa_score=None, save_path='panel.png'):
    """Save a single validation panel with 5-6 sub-images."""
    import matplotlib.pyplot as plt

    def _to_np(t, denorm=False):
        img = t.detach().cpu()
        if img.dim() == 3:
            img = img.permute(1, 2, 0).numpy()
        else:
            img = img.numpy()
        if denorm:
            img = (img + 1) / 2
        return np.clip(img, 0, 1)

    n_cols = 6 if dsa_score is not None else 5
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))
    for ax in axes:
        ax.axis('off')

    orig_np = _to_np(orig, denorm=True)
    aug_np = _to_np(aug, denorm=True)
    recon_np = _to_np(recon, denorm=True)
    gt_np = _to_np(gt_mask)
    if gt_np.ndim == 3:
        gt_np = gt_np.mean(axis=2)

    anom_np = _to_np(anomaly)
    if anom_np.ndim == 3:
        anom_np = anom_np.mean(axis=2)
    anom_np = (anom_np - anom_np.min()) / (anom_np.max() - anom_np.min() + 1e-8)

    cmap = 'gray' if orig_np.ndim == 2 else None
    axes[0].imshow(orig_np, cmap=cmap); axes[0].set_title('Original')
    axes[1].imshow(aug_np, cmap=cmap); axes[1].set_title('Synthetic Anomaly')
    axes[2].imshow(gt_np, cmap='gray'); axes[2].set_title('GT Mask')
    axes[3].imshow(recon_np, cmap=cmap); axes[3].set_title('Reconstruction')
    axes[4].imshow(aug_np, cmap=cmap)
    axes[4].imshow(anom_np, cmap='jet', alpha=0.5)
    axes[4].set_title('Anomaly Heatmap')

    if dsa_score is not None:
        dsa_np = _to_np(dsa_score)
        if dsa_np.ndim == 3:
            dsa_np = dsa_np.mean(axis=2)
        axes[5].imshow(dsa_np, cmap='hot', vmin=0, vmax=1)
        axes[5].set_title('DSA Score (Step)')

    fig.tight_layout(pad=0.5)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)