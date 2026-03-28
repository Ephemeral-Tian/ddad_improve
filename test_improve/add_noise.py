import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os

# ==============================
# 🔧 配置参数（直接修改这里）
# ==============================
image_path = r"F:\WorkSpace\reconstruction-model\DDAD\datasets\MVTec-AD\weld\train\good\A_DJ-RT-20220621-13_slice_2.png"          # 输入图像路径
timestep = 50                    # 时间步 t ∈ [0, trajectory_steps - 1]
trajectory_steps = 1000           # 总扩散步数 T
beta_start = 0.0001
beta_end = 0.02
device = "cuda"                    # 或 "cuda"

# ==============================
# 📦 加噪函数
# ==============================
def add_noise_to_tensor(x_0, t, trajectory_steps, beta_start, beta_end, device):
    betas = np.linspace(beta_start, beta_end, trajectory_steps, dtype=np.float64)
    betas_torch = torch.tensor(betas, dtype=torch.float32, device=device)
    alphas = 1.0 - betas_torch
    alphas_bar = torch.cumprod(alphas, dim=0)
    at = alphas_bar[t].view(1, 1, 1, 1)

    epsilon = torch.randn_like(x_0, device=device)
    x_t = torch.sqrt(at) * x_0 + torch.sqrt(1.0 - at) * epsilon
    x_t = torch.clamp(x_t, 0.0, 1.0)
    return x_t

# ==============================
# ▶️ 主程序：加载、加噪、可视化
# ==============================
if __name__ == "__main__":
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图像不存在: {image_path}")

    # 加载图像
    img = Image.open(image_path).convert("RGB")
    transform = transforms.ToTensor()
    x_0 = transform(img).unsqueeze(0).to(device)  # (1, C, H, W)

    # 加噪
    x_t = add_noise_to_tensor(
        x_0, timestep, trajectory_steps, beta_start, beta_end, device
    )

    # 转为 numpy (H, W, C)，用于 matplotlib 显示
    orig_np = x_0.squeeze(0).permute(1, 2, 0).cpu().numpy()
    noisy_np = x_t.squeeze(0).permute(1, 2, 0).cpu().numpy()

    # 可视化
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(orig_np)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(noisy_np)
    plt.title(f"Noisy Image (t={timestep})")
    plt.axis("off")

    plt.tight_layout()
    plt.show()