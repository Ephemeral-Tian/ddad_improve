import matplotlib.pyplot as plt
from torchvision.transforms import transforms
import numpy as np
import torch
import os
from dataset import *


def visualalize_reconstruction(input, recon, target):
    plt.figure(figsize=(11,11))
    plt.subplot(1, 3, 1).axis('off')
    plt.subplot(1, 3, 2).axis('off')
    plt.subplot(1, 3, 3).axis('off')

    plt.subplot(1, 3, 1)
    plt.imshow(show_tensor_image(input))
    plt.title('input image')
    

    plt.subplot(1, 3, 2)
    plt.imshow(show_tensor_mask(recon))
    plt.title('recon image')

    plt.subplot(1, 3, 3)
    plt.imshow(show_tensor_mask(target))
    plt.title('target image')


    k = 0
    while os.path.exists('results/heatmap{}.png'.format(k)):
        k += 1
    plt.savefig('results/heatmap{}.png'.format(k))
    plt.close()


# def visualize_reconstructed(input, data,s):
#     fig, axs = plt.subplots(int(len(data)/5),6)
#     row = 0
#     col = 1
#     axs[0,0].imshow(show_tensor_image(input))
#     axs[0, 0].get_xaxis().set_visible(False)
#     axs[0, 0].get_yaxis().set_visible(False)
#     axs[0,0].set_title('input')
#     for i, img in enumerate(data):
#         axs[row, col].imshow(show_tensor_image(img))
#         axs[row, col].get_xaxis().set_visible(False)
#         axs[row, col].get_yaxis().set_visible(False)
#         axs[row, col].set_title(str(i))
#         col += 1
#         if col == 6:
#             row += 1
#             col = 0
#     col = 6
#     row = int(len(data)/5)
#     remain = col * row - len(data) -1
#     for j in range(remain):
#         col -= 1
#         axs[row-1, col].remove()
#         axs[row-1, col].get_xaxis().set_visible(False)
#         axs[row-1, col].get_yaxis().set_visible(False)
        
    
        
#     plt.subplots_adjust(left=0.1,
#                     bottom=0.1,
#                     right=0.9,
#                     top=0.9,
#                     wspace=0.4,
#                     hspace=0.4)
#     k = 0

#     while os.path.exists(f'results/reconstructed{k}{s}.png'):
#         k += 1
#     plt.savefig(f'results/reconstructed{k}{s}.png')
#     plt.close()



def visualize(image, noisy_image, GT, pred_mask, anomaly_map, category) :
    os.makedirs('results', exist_ok=True)

    def _resize_to(image_tensor, out_h, out_w, mode):
        tensor = image_tensor.detach().cpu()
        if tensor.dim() == 2:
            tensor = tensor.unsqueeze(0).unsqueeze(0)
        elif tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        if mode == 'nearest':
            resized = torch.nn.functional.interpolate(tensor, size=(out_h, out_w), mode=mode)
        else:
            resized = torch.nn.functional.interpolate(tensor, size=(out_h, out_w), mode=mode, align_corners=False)
        return resized.squeeze(0)

    def _to_hwc_numpy(tensor, is_normalized_image=False):
        if isinstance(tensor, torch.Tensor):
            tensor = tensor.detach().cpu()
        if len(tensor.shape) == 4:
            tensor = tensor[0]
        if tensor.shape[0] == 1:
            array = tensor.squeeze(0).numpy()
        else:
            array = tensor.permute(1, 2, 0).numpy()
        if is_normalized_image:
            array = (array + 1.0) / 2.0
        return np.clip(array, 0.0, 1.0)

    for idx, img in enumerate(image):
        in_h, in_w = image[idx].shape[-2], image[idx].shape[-1]

        recon_resized = _resize_to(noisy_image[idx], in_h, in_w, mode='bilinear')
        gt_resized = _resize_to(GT[idx], in_h, in_w, mode='nearest')
        pred_resized = _resize_to(pred_mask[idx], in_h, in_w, mode='nearest')
        heat_resized = _resize_to(anomaly_map[idx], in_h, in_w, mode='bilinear')

        input_img = _to_hwc_numpy(image[idx], is_normalized_image=True)
        recon_img = _to_hwc_numpy(recon_resized, is_normalized_image=True)
        gt_img = _to_hwc_numpy(gt_resized, is_normalized_image=False)
        pred_img = _to_hwc_numpy(pred_resized, is_normalized_image=False)
        heat_img = _to_hwc_numpy(heat_resized, is_normalized_image=False)

        if heat_img.ndim == 3:
            heat_img = heat_img.mean(axis=2)
        heat_img = (heat_img - heat_img.min()) / (heat_img.max() - heat_img.min() + 1e-8)

        fig, axes = plt.subplots(1, 5, figsize=(24, 5))
        for ax in axes:
            ax.axis('off')

        axes[0].imshow(input_img, cmap='gray' if input_img.ndim == 2 else None)
        axes[0].set_title('Image')

        axes[1].imshow(gt_img, cmap='gray')
        axes[1].set_title('Ground Truth')

        axes[2].imshow(recon_img, cmap='gray' if recon_img.ndim == 2 else None)
        axes[2].set_title('Reconstruction')

        axes[3].imshow(pred_img, cmap='gray')
        axes[3].set_title('Predicted Mask')

        axes[4].imshow(input_img, cmap='gray' if input_img.ndim == 2 else None)
        axes[4].imshow(heat_img, cmap='jet', alpha=0.45)
        if pred_img.ndim == 3:
            pred_contour = pred_img.squeeze(-1)
        else:
            pred_contour = pred_img
        axes[4].contour(pred_contour, levels=[0.5], colors='red', linewidths=1.5)
        axes[4].set_title('Heatmap Overlay')

        fig.tight_layout(pad=0.8)
        fig.savefig('results/{}sample{}_fivepanel.png'.format(category, idx), dpi=200, bbox_inches='tight')
        plt.close()



def show_tensor_image(image):
    reverse_transforms = transforms.Compose([
        transforms.Lambda(lambda t: (t + 1) / (2)),
        transforms.Lambda(lambda t: t.permute(1, 2, 0)), # CHW to HWC
        transforms.Lambda(lambda t: t * 255.),
        transforms.Lambda(lambda t: t.cpu().numpy().astype(np.uint8)),
    ])

    # Takes the first image of batch
    if len(image.shape) == 4:
        image = image[0, :, :, :] 
    return reverse_transforms(image)

def show_tensor_mask(image):
    reverse_transforms = transforms.Compose([
        # transforms.Lambda(lambda t: (t + 1) / (2)),
        transforms.Lambda(lambda t: t.permute(1, 2, 0)), # CHW to HWC
        transforms.Lambda(lambda t: t.cpu().numpy().astype(np.int8)),
    ])

    # Takes the first image of batch
    if len(image.shape) == 4:
        image = image[0, :, :, :] 
    return reverse_transforms(image)
        

