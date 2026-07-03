import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluate import calculate_psnr, calculate_ssim


# ============================================================
# PLACEHOLDER MODELS
# Replace these with Samruddhi's and Jay's real model classes
# once they share their model.py files. Everything below this
# section (the pipeline logic) will NOT need to change.
# ============================================================

class DummySuperResolutionModel(nn.Module):
    """Placeholder for Samruddhi's model: 200m TIR -> 100m TIR"""
    def forward(self, x):
        # Simple 2x upscale as a stand-in for real super-resolution
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


class DummyColorizationModel(nn.Module):
    """Placeholder for Jay's model: 100m TIR -> 100m RGB"""
    def forward(self, x):
        # Fake colorization: just repeat the single channel into 3 channels
        return x.repeat(1, 3, 1, 1)


# ============================================================
# PIPELINE
# ============================================================

def load_dummy_tir_image(size=128):
    """
    Simulates loading a raw 200m TIR satellite image.
    Later: replace this with rasterio.open(path).read()
    """
    return torch.rand(1, 1, size, size)  # (batch, channel, H, W)


def run_pipeline(tir_input: torch.Tensor, sr_model: nn.Module, color_model: nn.Module) -> dict:
    """
    Runs the full pipeline: TIR -> Super-Resolution -> Colorization
    Returns the final RGB output plus timing info.
    """
    start_time = time.time()

    sr_model.eval()
    color_model.eval()

    with torch.no_grad():
        tir_100m = sr_model(tir_input)
        rgb_output = color_model(tir_100m)

    elapsed = time.time() - start_time

    return {
        "tir_100m": tir_100m,
        "rgb_output": rgb_output,
        "inference_time_seconds": elapsed,
    }


if __name__ == "__main__":
    print("Running end-to-end inference pipeline (with dummy models)...\n")

    # Step 1: Load input
    tir_input = load_dummy_tir_image(size=128)
    print(f"Input TIR shape: {tir_input.shape}")

    # Step 2: Initialize models (swap these for real ones later)
    sr_model = DummySuperResolutionModel()
    color_model = DummyColorizationModel()

    # Step 3: Run pipeline
    result = run_pipeline(tir_input, sr_model, color_model)

    print(f"Super-resolved TIR shape: {result['tir_100m'].shape}")
    print(f"Colorized RGB shape: {result['rgb_output'].shape}")
    print(f"Inference time: {result['inference_time_seconds']:.4f} seconds\n")

    # Step 4: Run evaluation metrics (comparing output to itself just to test code works)
    tir_np = result["tir_100m"].squeeze().numpy()
    rgb_np = result["rgb_output"].squeeze().permute(1, 2, 0).numpy()

    fake_ground_truth_rgb = rgb_np + np.random.normal(0, 0.05, rgb_np.shape).astype(np.float32)
    fake_ground_truth_rgb = np.clip(fake_ground_truth_rgb, 0, 1)

    psnr_score = calculate_psnr(fake_ground_truth_rgb, rgb_np)
    ssim_score = calculate_ssim(fake_ground_truth_rgb, rgb_np)

    print(f"PSNR vs fake ground truth: {psnr_score:.2f} dB")
    print(f"SSIM vs fake ground truth: {ssim_score:.4f}")

    print("\n(Pipeline plumbing confirmed working. Swap DummySuperResolutionModel")
    print("and DummyColorizationModel with real models when ready.)")