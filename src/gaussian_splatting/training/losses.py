from numbers import Real

import torch
from torch.nn.functional import conv2d, l1_loss


def l1_dssim_loss(
    image_gt: torch.Tensor, image_pred: torch.Tensor, lambda_coef: float
) -> torch.Tensor:
    """Compute the weighted L1 and D-SSIM reconstruction loss from 3DGS.

    The loss is (1 - lambda_coef) * L1 + lambda_coef * (1 - SSIM).
    The paper uses lambda_coef=0.2. SSIM uses an 11-pixel Gaussian
    window with sigma 1.5, a fixed data range of 1.0, and zero padding.

    Args:
        image_gt: Ground-truth RGB image of shape (3, H, W) or batch
            of shape (N, 3, H, W). Must be floating point and normalized
            to [0, 1].
        image_pred: Predicted RGB images with the same shape, dtype, device,
            and normalization as image_gt. Pixel values are not checked or
            clamped, preserving gradients through predictions.
        lambda_coef: D-SSIM weight in [0, 1].

    Returns:
        Scalar tensor containing the mean reconstruction loss over the batch,
        channels, and pixels, with gradients connected to image_pred.

    Raises:
        TypeError: If images are not floating-point tensors or lambda_coef
            is not a real number.
        ValueError: If image shapes, dtypes, or devices differ, dimensions
            are unsupported or empty, or lambda_coef is outside [0, 1].
    """
    for name, image in (("image_gt", image_gt), ("image_pred", image_pred)):
        if not isinstance(image, torch.Tensor) or not image.is_floating_point():
            raise TypeError(f"{name} must be a floating-point torch.Tensor")
    if image_gt.shape != image_pred.shape:
        raise ValueError("Images must have the same shape")
    if image_gt.dtype != image_pred.dtype or image_gt.device != image_pred.device:
        raise ValueError("Images must have the same dtype and device")
    if image_gt.ndim not in (3, 4) or image_gt.shape[-3] != 3:
        raise ValueError("Images must have shape (3, H, W) or (N, 3, H, W)")
    if image_gt.numel() == 0:
        raise ValueError("Images must be nonempty")
    if isinstance(lambda_coef, bool) or not isinstance(lambda_coef, Real):
        raise TypeError("lambda_coef must be a real number")
    if not 0.0 <= lambda_coef <= 1.0:
        raise ValueError("lambda_coef must be in [0, 1]")

    if image_gt.ndim == 3:
        image_gt = image_gt.unsqueeze(0)
        image_pred = image_pred.unsqueeze(0)

    if lambda_coef == 0.0:
        return l1_loss(image_pred, image_gt)
    loss, _ = reconstruction_loss_and_ssim(image_gt, image_pred, lambda_coef)
    return loss


def reconstruction_loss_and_ssim(
    image_gt: torch.Tensor, image_pred: torch.Tensor, lambda_coef: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the reconstruction loss and SSIM from a single SSIM calculation.

    Args:
        image_gt: Validated ground-truth RGB batch of shape (N, 3, H, W).
        image_pred: Predicted RGB batch matching the target.
        lambda_coef: D-SSIM weight in [0, 1].

    Returns:
        Scalar reconstruction loss and mean SSIM, both tensor values.
    """
    ssim = _structural_similarity(image_pred, image_gt)
    loss = l1_loss(image_pred, image_gt)
    if lambda_coef != 0.0:
        loss = (1.0 - lambda_coef) * loss + lambda_coef * (1.0 - ssim)
    return loss, ssim


def selected_tile_loss(
    target: torch.Tensor,
    prediction: torch.Tensor,
    core: torch.Tensor,
    tile_size: int,
    lambda_coef: float,
) -> torch.Tensor:
    """Average L1 and the usual local SSIM over selected tile pixels.

    The prediction must contain the five-pixel neighborhood around every
    selected pixel. Tiles outside that neighborhood may be zero.
    """
    height, width = target.shape[-2:]
    selected = core.repeat_interleave(tile_size, 0).repeat_interleave(tile_size, 1)[
        :height, :width
    ]
    count = selected.sum() * prediction.shape[0]
    error = ((prediction - target).abs() * selected).sum() / count
    if lambda_coef == 0:
        return error
    similarity = _structural_similarity(prediction[None], target[None], selected)
    return (1 - lambda_coef) * error + lambda_coef * (1 - similarity)


def _structural_similarity(
    prediction: torch.Tensor,
    target: torch.Tensor,
    selected: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the mean structural similarity (SSIM) of RGB image batches.

    Local statistics use a zero-padded 11 × 11 Gaussian window with a
    standard deviation of 1.5 and a fixed image data range of 1.0.

    Args:
        prediction: Predicted RGB images as a floating-point tensor of shape
            (N, 3, H, W) with values in [0, 1].
        target: Ground-truth RGB images with the same shape, dtype, device,
            and data range as prediction.
        selected: Optional spatial mask for the pixels included in the mean.

    Returns:
        Scalar tensor containing SSIM averaged over the batch, channels,
        and spatial dimensions.
    """
    coordinates = torch.arange(-5, 6, device=prediction.device, dtype=prediction.dtype)
    gaussian = torch.exp(-0.5 * (coordinates / 1.5).square())
    gaussian = gaussian / gaussian.sum()
    window = torch.outer(gaussian, gaussian).expand(3, 1, 11, 11).contiguous()

    def local_mean(image: torch.Tensor) -> torch.Tensor:
        return conv2d(image, window, padding=5, groups=3)

    mean_pred = local_mean(prediction)
    mean_target = local_mean(target)
    mean_pred_sq = mean_pred.square()
    mean_target_sq = mean_target.square()
    mean_product = mean_pred * mean_target
    var_pred = local_mean(prediction.square()) - mean_pred_sq
    var_target = local_mean(target.square()) - mean_target_sq
    covariance = local_mean(prediction * target) - mean_product

    luminance_stabilizer = 0.01**2
    contrast_stabilizer = 0.03**2
    luminance = (2.0 * mean_product + luminance_stabilizer) / (
        mean_pred_sq + mean_target_sq + luminance_stabilizer
    )
    contrast = (2.0 * covariance + contrast_stabilizer) / (
        var_pred + var_target + contrast_stabilizer
    )
    values = luminance * contrast
    if selected is None:
        return values.mean()
    return (values * selected).sum() / (
        selected.sum() * values.shape[0] * values.shape[1]
    )
