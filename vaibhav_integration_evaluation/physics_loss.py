import torch
import torch.nn.functional as F


def thermal_consistency_loss(tir_input: torch.Tensor, rgb_output: torch.Tensor) -> torch.Tensor:
    """
    Checks that bright (hot) areas in TIR correspond to sensible brightness in RGB output.
    tir_input: (B, 1, H, W) - grayscale thermal image, values 0-1
    rgb_output: (B, 3, H, W) - generated RGB image, values 0-1
    """
    # Convert RGB to grayscale using standard luminance weights
    rgb_gray = 0.2989 * rgb_output[:, 0:1] + 0.5870 * rgb_output[:, 1:2] + 0.1140 * rgb_output[:, 2:3]

    # Both should have similar overall brightness pattern
    loss = F.mse_loss(rgb_gray, tir_input)
    return loss


def radiometric_consistency_loss(tir_input: torch.Tensor, rgb_output: torch.Tensor) -> torch.Tensor:
    """
    Checks that relative brightness ORDER between pixels is preserved (correlation-based).
    """
    rgb_gray = 0.2989 * rgb_output[:, 0:1] + 0.5870 * rgb_output[:, 1:2] + 0.1140 * rgb_output[:, 2:3]

    # Flatten to compare pixel-wise correlation
    tir_flat = tir_input.flatten(1)
    rgb_flat = rgb_gray.flatten(1)

    tir_centered = tir_flat - tir_flat.mean(dim=1, keepdim=True)
    rgb_centered = rgb_flat - rgb_flat.mean(dim=1, keepdim=True)

    correlation = (tir_centered * rgb_centered).sum(dim=1) / (
        torch.sqrt((tir_centered ** 2).sum(dim=1)) * torch.sqrt((rgb_centered ** 2).sum(dim=1)) + 1e-8
    )

    # We want correlation close to 1, so loss = 1 - correlation
    loss = (1 - correlation).mean()
    return loss


def structural_consistency_loss(tir_input: torch.Tensor, rgb_output: torch.Tensor) -> torch.Tensor:
    """
    Checks that edges (structure/boundaries) match between TIR input and RGB output.
    Uses Sobel filter to detect edges in both images and compares them.
    """
    rgb_gray = 0.2989 * rgb_output[:, 0:1] + 0.5870 * rgb_output[:, 1:2] + 0.1140 * rgb_output[:, 2:3]

    # Sobel filters for edge detection (horizontal and vertical)
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)

    sobel_x = sobel_x.to(tir_input.device)
    sobel_y = sobel_y.to(tir_input.device)

    tir_edges_x = F.conv2d(tir_input, sobel_x, padding=1)
    tir_edges_y = F.conv2d(tir_input, sobel_y, padding=1)
    tir_edges = torch.sqrt(tir_edges_x ** 2 + tir_edges_y ** 2 + 1e-8)

    rgb_edges_x = F.conv2d(rgb_gray, sobel_x, padding=1)
    rgb_edges_y = F.conv2d(rgb_gray, sobel_y, padding=1)
    rgb_edges = torch.sqrt(rgb_edges_x ** 2 + rgb_edges_y ** 2 + 1e-8)

    loss = F.l1_loss(rgb_edges, tir_edges)
    return loss


def emissivity_consistency_loss(tir_input: torch.Tensor, rgb_output: torch.Tensor) -> torch.Tensor:
    """
    Simplified physics constraint: checks that predicted material colors have
    thermal brightness roughly consistent with their known emissivity range.

    Approximate emissivity-based expected TIR brightness ranges (0-1 normalized):
    - Water (blue-ish RGB): should show HIGH thermal emission -> bright TIR
    - Vegetation (green-ish RGB): HIGH emission -> bright-ish TIR
    - Urban/metal (gray-ish RGB): LOW emission -> should NOT be forced bright
    """
    r, g, b = rgb_output[:, 0:1], rgb_output[:, 1:2], rgb_output[:, 2:3]

    # crude "soft masks" based on color dominance (not a real classifier, just a heuristic)
    water_mask = torch.sigmoid((b - r) * 5) * torch.sigmoid((b - g) * 5)
    vegetation_mask = torch.sigmoid((g - r) * 5) * torch.sigmoid((g - b) * 5)

    # Expected: water & vegetation pixels should have relatively higher TIR emission values
    # Penalize if water/vegetation regions have very LOW tir_input (physically inconsistent)
    expected_high_emission_mask = torch.clamp(water_mask + vegetation_mask, 0, 1)

    # loss = penalty when TIR is low but mask says "should emit strongly"
    inconsistency = expected_high_emission_mask * F.relu(0.5 - tir_input)
    loss = inconsistency.mean()
    return loss


def total_physics_loss(tir_input: torch.Tensor, rgb_output: torch.Tensor, weights=None) -> dict:
    """
    Combines all 4 physics losses with configurable weights.
    Returns a dict with individual losses + weighted total.
    """
    if weights is None:
        weights = {"thermal": 1.0, "radiometric": 1.0, "structural": 1.0, "emissivity": 0.5}

    l_thermal = thermal_consistency_loss(tir_input, rgb_output)
    l_radiometric = radiometric_consistency_loss(tir_input, rgb_output)
    l_structural = structural_consistency_loss(tir_input, rgb_output)
    l_emissivity = emissivity_consistency_loss(tir_input, rgb_output)

    total = (
        weights["thermal"] * l_thermal
        + weights["radiometric"] * l_radiometric
        + weights["structural"] * l_structural
        + weights["emissivity"] * l_emissivity
    )

    return {
        "thermal_loss": l_thermal.item(),
        "radiometric_loss": l_radiometric.item(),
        "structural_loss": l_structural.item(),
        "emissivity_loss": l_emissivity.item(),
        "total_physics_loss": total.item(),
        "total_tensor": total,  # keep tensor for backprop
    }


if __name__ == "__main__":
    print("Testing physics_loss.py with dummy tensors...\n")

    # Dummy batch: 2 images, 256x256
    tir_dummy = torch.rand(2, 1, 256, 256)   # thermal input, grayscale
    rgb_dummy = torch.rand(2, 3, 256, 256)   # generated RGB output

    results = total_physics_loss(tir_dummy, rgb_dummy)

    print(f"Thermal Consistency Loss:     {results['thermal_loss']:.4f}")
    print(f"Radiometric Consistency Loss: {results['radiometric_loss']:.4f}")
    print(f"Structural Consistency Loss:  {results['structural_loss']:.4f}")
    print(f"Emissivity Consistency Loss:  {results['emissivity_loss']:.4f}")
    print(f"TOTAL Physics Loss:           {results['total_physics_loss']:.4f}")
    print("\n(Values are meaningless with random dummy data — just confirming no crashes)")