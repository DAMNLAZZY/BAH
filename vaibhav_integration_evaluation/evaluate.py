import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import torch
from torchmetrics.image.fid import FrechetInceptionDistance


def calculate_psnr(original: np.ndarray, generated: np.ndarray) -> float:
    """
    Higher PSNR = generated image is closer to the original.
    Typical good values: 25-40 dB for image restoration tasks.
    """
    return psnr(original, generated, data_range=generated.max() - generated.min())


def calculate_ssim(original: np.ndarray, generated: np.ndarray) -> float:
    """
    SSIM ranges from -1 to 1. Closer to 1 = more structurally similar.
    """
    # channel_axis=-1 tells skimage the last dimension is color channels (for RGB)
    # for grayscale (TIR) images, we won't pass channel_axis
    if original.ndim == 3:
        return ssim(original, generated, channel_axis=-1, data_range=generated.max() - generated.min())
    else:
        return ssim(original, generated, data_range=generated.max() - generated.min())


if __name__ == "__main__":
    # Quick test with dummy data before real models exist
    print("Testing evaluate.py with dummy arrays...\n")

    # Test 1: Identical images (should give perfect scores)
    img_a = np.random.rand(256, 256, 3).astype(np.float32)
    img_b = img_a.copy()

    print("Test 1: Identical images")
    print(f"  PSNR: {calculate_psnr(img_a, img_b):.2f} dB  (expect: inf or very high)")
    print(f"  SSIM: {calculate_ssim(img_a, img_b):.4f}  (expect: 1.0)\n")

    # Test 2: Slightly noisy version (should give good but not perfect scores)
    img_c = img_a + np.random.normal(0, 0.05, img_a.shape).astype(np.float32)
    img_c = np.clip(img_c, 0, 1)

    print("Test 2: Slightly noisy image")
    print(f"  PSNR: {calculate_psnr(img_a, img_c):.2f} dB  (expect: 20-30 dB range)")
    print(f"  SSIM: {calculate_ssim(img_a, img_c):.4f}  (expect: 0.7-0.95 range)\n")

    # Test 3: Completely random/unrelated image (should give poor scores)
    img_d = np.random.rand(256, 256, 3).astype(np.float32)

    print("Test 3: Completely random image")
    print(f"  PSNR: {calculate_psnr(img_a, img_d):.2f} dB  (expect: low, ~8-10 dB)")
    print(f"  SSIM: {calculate_ssim(img_a, img_d):.4f}  (expect: near 0)")


def calculate_fid(real_images: torch.Tensor, generated_images: torch.Tensor) -> float:
    """
    real_images, generated_images: torch tensors of shape (N, 3, H, W)
    dtype must be uint8, values 0-255
    N = number of images in the batch (more = more reliable, 50+ ideal)
    """
    fid = FrechetInceptionDistance(feature=64)  # feature=64 is fastest/lightest variant
    fid.update(real_images, real=True)
    fid.update(generated_images, real=False)
    return fid.compute().item()


if __name__ == "__main__":
    print("\nTesting FID with dummy image batches...\n")

    # Create 10 fake "real" RGB images: shape (10, 3, 256, 256), uint8, 0-255
    real_batch = torch.randint(0, 255, (10, 3, 256, 256), dtype=torch.uint8)

    # Create 10 fake "generated" RGB images (different random noise)
    fake_batch = torch.randint(0, 255, (10, 3, 256, 256), dtype=torch.uint8)

    fid_score = calculate_fid(real_batch, fake_batch)
    print(f"FID score (dummy random data): {fid_score:.2f}")
    print("(This number is meaningless right now — just confirming the code runs without errors)")