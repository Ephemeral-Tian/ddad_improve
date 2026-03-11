from asyncio import constants
from typing import Any
import torch
from unet import *
from dataset import *
from visualize import *
from anomaly_map import *
from metrics import *
from feature_extractor import *
from reconstruction import *
from adaptive_patch_schedule import adaptive_patch_reconstruct
os.environ['CUDA_VISIBLE_DEVICES'] = "0,1,2"

class DDAD:
    def __init__(self, unet, config) -> None:
        self.test_dataset = Dataset_maker(
            root= config.data.data_dir,
            category=config.data.category,
            config = config,
            is_train=False,
        )
        self.testloader = torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size= config.data.test_batch_size,
            shuffle=False,
            num_workers= config.model.num_workers,
            drop_last=False,
        )
        self.unet = unet
        self.config = config
        self.reconstruction = Reconstruction(self.unet, self.config)
        self.transform = transforms.Compose([
                            transforms.CenterCrop((224)), 
                        ])

    def __call__(self) -> Any:
        feature_extractor = domain_adaptation(self.unet, self.config, fine_tune=False)
        feature_extractor.eval()
        
        labels_list = []
        predictions= []
        normal_predictions = []
        anomaly_map_list = []
        gt_list = []
        anomaly_map_list_vis = []
        gt_list_vis = []
        reconstructed_list = []
        forward_list = []



        use_adaptive = hasattr(self.config.model, 'adaptive_step') and self.config.model.adaptive_step.enabled

        threshold_cfg = getattr(self.config.metrics, 'threshold', None)
        threshold_mode = 'youden'
        if threshold_cfg is not None and hasattr(threshold_cfg, 'mode'):
            threshold_mode = str(threshold_cfg.mode).lower()

        normal_source = 'train_good'
        if threshold_cfg is not None and hasattr(threshold_cfg, 'normal_source'):
            normal_source = str(threshold_cfg.normal_source).lower()

        if threshold_mode == 'normal_quantile':
            if normal_source == 'test_good':
                normal_predictions = []
            else:
                train_dataset = Dataset_maker(
                    root=self.config.data.data_dir,
                    category=self.config.data.category,
                    config=self.config,
                    is_train=True,
                )

                # 验证集分割: 只用末尾 val_split 比例的样本做阈值标定
                val_split = 0.2
                if threshold_cfg is not None and hasattr(threshold_cfg, 'val_split'):
                    val_split = float(threshold_cfg.val_split)
                n_total = len(train_dataset)
                n_val = max(1, int(n_total * val_split))
                n_train = n_total - n_val
                _, val_dataset = torch.utils.data.random_split(
                    train_dataset, [n_train, n_val],
                    generator=torch.Generator().manual_seed(42),
                )

                train_loader = torch.utils.data.DataLoader(
                    val_dataset,
                    batch_size=self.config.data.test_batch_size,
                    shuffle=False,
                    num_workers=self.config.model.num_workers,
                    drop_last=False,
                )
                print('Threshold calibration: using {} held-out normal samples (val_split={})'.format(n_val, val_split))

                with torch.no_grad():
                    for input, _ in train_loader:
                        input = input.to(self.config.model.device)
                        if use_adaptive:
                            x0_train = adaptive_patch_reconstruct(
                                input, self.reconstruction, feature_extractor, self.config
                            )
                        else:
                            x0_train = self.reconstruction(input, input, self.config.model.w)[-1]

                        train_anomaly_map = heat_map(x0_train, input, feature_extractor, self.config)
                        train_anomaly_map = self.transform(train_anomaly_map)
                        for pred in train_anomaly_map:
                            normal_predictions.append(torch.max(pred).item())

                import numpy as np
                np_scores = np.array(normal_predictions)
                print('Normal scores: min={:.6f}, max={:.6f}, mean={:.6f}, std={:.6f}'.format(
                    np_scores.min(), np_scores.max(), np_scores.mean(), np_scores.std()))

        with torch.no_grad():
            for input, gt, labels in self.testloader:
                input = input.to(self.config.model.device)
                if use_adaptive:
                    x0 = adaptive_patch_reconstruct(
                        input, self.reconstruction, feature_extractor, self.config
                    )
                else:
                    x0 = self.reconstruction(input, input, self.config.model.w)[-1]
                anomaly_map_raw = heat_map(x0, input, feature_extractor, self.config)

                # 可视化用: per-image min-max 归一化
                anomaly_map_vis = anomaly_map_raw.clone()
                for k in range(anomaly_map_vis.shape[0]):
                    a = anomaly_map_vis[k]
                    a_min = a.min()
                    a_max = a.max()
                    anomaly_map_vis[k] = (a - a_min) / (a_max - a_min + 1e-8)

                gt_vis = gt

                # scoring/metrics 用原始值
                anomaly_map = self.transform(anomaly_map_raw)
                gt = self.transform(gt)

                forward_list.append(input)
                anomaly_map_list.append(anomaly_map)
                anomaly_map_list_vis.append(anomaly_map_vis)


                gt_list.append(gt)
                gt_list_vis.append(gt_vis)
                reconstructed_list.append(x0)
                for pred, label in zip(anomaly_map, labels):
                    pred_score = torch.max(pred).item()
                    labels_list.append(0 if label == 'good' else 1)
                    predictions.append(pred_score)
                    if threshold_mode == 'normal_quantile' and normal_source == 'test_good' and label == 'good':
                        normal_predictions.append(pred_score)

        
        metric = Metric(labels_list, predictions, anomaly_map_list, gt_list, self.config)

        if threshold_mode == 'normal_quantile':
            normal_q = 0.995
            if threshold_cfg is not None and hasattr(threshold_cfg, 'normal_quantile'):
                normal_q = float(threshold_cfg.normal_quantile)
            fallback_to_youden = True
            if threshold_cfg is not None and hasattr(threshold_cfg, 'fallback_to_youden'):
                fallback_to_youden = bool(threshold_cfg.fallback_to_youden)

            try:
                metric.normal_quantile_threshold(normal_predictions, normal_q)
                # 应用阈值倍率
                threshold_multiplier = 1.0
                if threshold_cfg is not None and hasattr(threshold_cfg, 'threshold_multiplier'):
                    threshold_multiplier = float(threshold_cfg.threshold_multiplier)
                metric.threshold = metric.threshold * threshold_multiplier
                print('Threshold mode: normal_quantile, q={:.4f}, multiplier={:.1f}, threshold={:.6f}'.format(
                    normal_q, threshold_multiplier, metric.threshold))
            except ValueError as e:
                if fallback_to_youden:
                    metric.optimal_threshold()
                    print('Threshold mode: normal_quantile failed ({}). Fallback: youden, threshold={:.6f}'.format(e, metric.threshold))
                else:
                    raise
        else:
            metric.optimal_threshold()
            print('Threshold mode: youden, threshold={:.6f}'.format(metric.threshold))
        if self.config.metrics.auroc:
            print('AUROC: ({:.1f},{:.1f})'.format(metric.image_auroc() * 100, metric.pixel_auroc() * 100))
        if self.config.metrics.pro:
            print('PRO: {:.1f}'.format(metric.pixel_pro() * 100))
        if self.config.metrics.misclassifications:
            metric.miscalssified()
        reconstructed_list = torch.cat(reconstructed_list, dim=0)
        forward_list = torch.cat(forward_list, dim=0)
        anomaly_map_list = torch.cat(anomaly_map_list, dim=0)
        anomaly_map_list_vis = torch.cat(anomaly_map_list_vis, dim=0)
        pred_mask = (anomaly_map_list > metric.threshold).float()
        # 可视化 mask: 对归一化后的 anomaly_map 也计算一个对应的归一化阈值
        vis_min = anomaly_map_list.min()
        vis_max = anomaly_map_list.max()
        if vis_max > vis_min:
            threshold_vis = (metric.threshold - vis_min) / (vis_max - vis_min)
        else:
            threshold_vis = 0.5
        pred_mask_vis = (anomaly_map_list_vis > threshold_vis).float()
        gt_list = torch.cat(gt_list, dim=0)
        gt_list_vis = torch.cat(gt_list_vis, dim=0)
        if not os.path.exists('results'):
                os.mkdir('results')
        if self.config.metrics.visualisation:
            visualize(forward_list, reconstructed_list, gt_list_vis, pred_mask_vis, anomaly_map_list_vis, self.config.data.category)
