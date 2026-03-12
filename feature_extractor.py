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

        # Optimiser: include attn_head params if enabled
        optim_params = list(feature_extractor.parameters())
        if sa_enabled and attn_head is not None:
            attn_head.train()
            optim_params += list(attn_head.parameters())

        optimizer = torch.optim.AdamW(optim_params, lr=1e-4)
        torch.save(frozen_feature_extractor.state_dict(), os.path.join(os.path.join(os.getcwd(), config.model.checkpoint_dir), config.data.category,f'feat0'))
        reconstruction = Reconstruction(unet, config)

        # --- Synthetic anomaly generator ---
        syn_gen = None
        if sa_enabled:
            sa_cfg = config.model.spatial_attention
            dtd_dir = sa_cfg.get("dtd_dir", "datasets/dtd/images")
            syn_gen = SyntheticAnomalyGenerator(dtd_dir, config.data.image_size, config)
            attn_loss_weight = sa_cfg.get("loss_weight", 1.0)
            focal_gamma = sa_cfg.get("focal_gamma", 2.0)

        best_loss = float('inf')
        for epoch in range(config.model.DA_epochs):
            epoch_da_loss = 0.0
            epoch_attn_loss = 0.0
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

                # --- Spatial attention loss on synthetic anomalies ---
                sa_loss = torch.tensor(0.0, device=config.model.device)
                if sa_enabled and syn_gen is not None and attn_head is not None:
                    # Generate synthetic anomalies from the *target* half
                    aug_imgs, gt_masks, has_anom = syn_gen.generate_batch(target)
                    # Reconstruct synthetic anomaly images
                    aug_x0 = reconstruction(aug_imgs, aug_imgs, config.model.w_DA)[-1].to(config.model.device)
                    aug_x0_t = transform(aug_x0)
                    aug_t = transform(aug_imgs)

                    aug_fe = feature_extractor(aug_t)
                    aug_recon_fe = feature_extractor(aug_x0_t)

                    # Compute per-layer absolute feature diff
                    feat_diffs = [torch.abs(a - b) for a, b in zip(aug_fe, aug_recon_fe)]
                    attn_pred = attn_head(feat_diffs)  # (B, 1, H, W)

                    # GT mask to matching size
                    gt_masks_resized = F.interpolate(gt_masks, size=config.data.image_size,
                                                     mode='bilinear', align_corners=True)
                    # Focal BCE loss
                    sa_loss = _focal_bce(attn_pred, gt_masks_resized, gamma=focal_gamma)

                loss = da_loss + attn_loss_weight * sa_loss if sa_enabled else da_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_da_loss += da_loss.item()
                epoch_attn_loss += sa_loss.item() if sa_enabled else 0.0
                num_steps += 1

            avg_da = epoch_da_loss / max(num_steps, 1)
            avg_attn = epoch_attn_loss / max(num_steps, 1)
            if sa_enabled:
                print(f"Epoch {epoch+1} | DA Loss: {avg_da:.4f} | Attn Loss: {avg_attn:.4f} | Total: {avg_da + attn_loss_weight * avg_attn:.4f}")
            else:
                print(f"Epoch {epoch+1} | Loss: {avg_da:.4f}")

            total_loss = avg_da + (attn_loss_weight * avg_attn if sa_enabled else 0.0)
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
                print(f"Save best at epoch {epoch+1} with loss {best_loss:.6f}")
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

    if sa_enabled and attn_head is not None:
        return feature_extractor, attn_head
    return feature_extractor


def _focal_bce(pred, target, gamma=2.0):
    """Focal binary cross-entropy loss for class-imbalanced mask prediction."""
    bce = F.binary_cross_entropy(pred, target, reduction='none')
    pt = torch.where(target > 0.5, pred, 1 - pred)
    focal_weight = (1 - pt) ** gamma
    return (focal_weight * bce).mean()