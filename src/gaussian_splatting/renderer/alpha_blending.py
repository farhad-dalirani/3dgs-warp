import torch


def gaussian_falloff_2d(
    pixels_xy: torch.Tensor,
    mean_px: torch.Tensor,
    conic: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate one projected Gaussian at a collection of image pixels.

    For displacement ``(dx, dy)`` and packed conic ``(A, B, C)``, the power is
    ``-0.5 * (A*dx^2 + 2*B*dx*dy + C*dy^2)``. Its exponential is the unscaled
    Gaussian weight; opacity multiplication and alpha clamping are deliberately
    left to the compositing stage.

    Args:
        pixels_xy: Pixel coordinates with shape ``(P, 2)``.
        mean_px: Projected Gaussian center with shape ``(2,)``.
        conic: Packed inverse-covariance coefficients ``(A, B, C)`` with
            shape ``(3,)``, representing ``[[A, B], [B, C]]``.

    Returns:
        A tuple containing the Gaussian power and ``exp(power)``, each with
        shape ``(P,)``.

    Raises:
        TypeError: If an input is not floating point.
        ValueError: If shapes, dtypes, or devices are incompatible.
    """
    tensors = {"pixels_xy": pixels_xy, "mean_px": mean_px, "conic": conic}
    for name, tensor in tensors.items():
        if not torch.is_floating_point(tensor):
            raise TypeError(f"{name} must have a floating-point dtype")
    if pixels_xy.ndim != 2 or pixels_xy.shape[1] != 2:
        raise ValueError(
            f"Expected pixels_xy shape (P, 2), received {tuple(pixels_xy.shape)}"
        )
    if mean_px.shape != (2,):
        raise ValueError(
            f"Expected mean_px shape (2,), received {tuple(mean_px.shape)}"
        )
    if conic.shape != (3,):
        raise ValueError(f"Expected conic shape (3,), received {tuple(conic.shape)}")
    if not (pixels_xy.device == mean_px.device == conic.device):
        raise ValueError("pixels_xy, mean_px, and conic must use the same device")
    if not (pixels_xy.dtype == mean_px.dtype == conic.dtype):
        raise ValueError("pixels_xy, mean_px, and conic must use the same dtype")

    delta = pixels_xy - mean_px
    dx, dy = delta.unbind(dim=1)
    conic_a, conic_b, conic_c = conic
    power = -0.5 * (
        conic_a * dx.square() + 2.0 * conic_b * dx * dy + conic_c * dy.square()
    )
    return power, torch.exp(power)
