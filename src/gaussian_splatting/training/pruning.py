import torch


def retained_mask(
    opacity_logits: torch.Tensor,
    log_scales: torch.Tensor,
    scene_extent: float,
    max_radii_px: torch.Tensor | None,
    *,
    prune_large: bool,
) -> torch.Tensor:
    """Keep Gaussians with opacity of at least 0.005.

    When size pruning is enabled, also reject Gaussians whose largest world
    scale exceeds 10 percent of the scene extent or whose measured screen
    radius exceeds 20 pixels.

    Args:
        opacity_logits: Per-Gaussian opacity logits with shape (N, 1).
        log_scales: Per-axis log scales with shape (N, 3).
        scene_extent: Radius of the training scene in world units.
        max_radii_px: Largest observed pixel radius per Gaussian with shape
            (N,), or None to skip the screen-space size check.
        prune_large: Enable world-space and measured screen-space limits.

    Returns:
        Boolean tensor with shape (N,), where True keeps the Gaussian.
    """
    keep = opacity_logits.squeeze(-1).sigmoid() >= 0.005
    if prune_large:
        keep &= log_scales.amax(dim=1).exp() <= 0.1 * scene_extent
        if max_radii_px is not None:
            keep &= max_radii_px <= 20
    return keep
