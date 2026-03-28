import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf
from skimage import img_as_float32
from skimage.restoration import denoise_wavelet
import pywt

# ==============================
# 用户配置
# ==============================
IMAGE_PATH = r"F:\WorkSpace\reconstruction-model\DDAD\datasets\MVTec-AD\weld\test\abnormal\A_DJ-RT-20220623-29_slice_0.png"
SIGMA = 5  # 噪声估计（用于计算小波阈值）


# ==============================
# Anscombe 变换（同前）
# ==============================
def anscombe_transform(img):
    img = img_as_float32(img)
    return 2.0 * np.sqrt(np.clip(img, 0, None) + 3.0 / 8.0)


def inverse_anscombe_transform(transformed_img):
    transformed_img = np.asarray(transformed_img)
    inv = (transformed_img / 2.0) ** 2 - 0.25
    correction = (1.0 / 8.0) * np.exp(-transformed_img ** 2 / 4.0) * (
            np.sqrt(np.pi) / 2.0 * (1 + erf(transformed_img / 2.0))
    )
    return np.clip(inv - correction, 0, None)


# ==============================
# 小波去噪函数
# ==============================
def wavelet_denoise_skimage(img_float, sigma_psd):
    return denoise_wavelet(
        image=img_float,
        sigma=sigma_psd,           # 必须提供 sigma
        wavelet='db4',
        method='BayesShrink',
        rescale_sigma=True,
        channel_axis=None          # 明确指定：单通道图像
    )


# ==============================
# 主流程
# ==============================
def main():
    # 读图
    img = cv2.imread(IMAGE_PATH, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {IMAGE_PATH}")

    print(f"图像形状: {img.shape}, 类型: {img.dtype}")

    # 转 float
    img_float = img_as_float32(img)

    # 归一化 sigma
    if img.dtype == np.uint8:
        sigma_psd = SIGMA / 255.0
    elif img.dtype == np.uint16:
        sigma_psd = SIGMA / 65535.0
    else:
        sigma_psd = SIGMA

    # Anscombe 变换
    img_ans = anscombe_transform(img_float)

    # 小波去噪（使用 skimage 的 denoise_wavelet）
    print("⏳ 正在执行小波去噪...")
    img_wav = wavelet_denoise_skimage(img_ans, sigma_psd)

    # 逆 Anscombe
    img_denoised_float = inverse_anscombe_transform(img_wav)

    # 转回显示格式
    if img.dtype == np.uint8:
        orig_disp = img
        denoised_disp = np.clip(img_denoised_float * 255, 0, 255).astype(np.uint8)
    else:
        orig_disp = (img // 256).astype(np.uint8) if img.dtype == np.uint16 else img
        denoised_disp = np.clip(img_denoised_float * 255, 0, 255).astype(np.uint8)

    # 可视化
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(orig_disp, cmap='gray')
    plt.title("Original")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(denoised_disp, cmap='gray')
    plt.title("Denoised (Anscombe + Wavelet)")
    plt.axis('off')

    plt.tight_layout()
    plt.show()

    print("✅ 小波去噪完成！")


if __name__ == "__main__":
    main()