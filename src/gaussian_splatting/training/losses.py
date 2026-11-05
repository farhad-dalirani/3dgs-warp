from numbers import Real

import torch
from torchmetrics.functional.image import structural_similarity_index_measure as ssim
from torchmetrics.functional.regression import mean_absolute_error


def l1_dssim_loss(
    image_gt: torch.Tensor, image_pred: torch.Tensor, lambda_coef: float
) -> torch.Tensor:
    """Compute the weighted L1 and D-SSIM reconstruction loss from 3DGS.

    The loss is ``(1 - lambda_coef) * L1 + lambda_coef * (1 - SSIM)``.
    The paper uses ``lambda_coef=0.2``. SSIM uses an 11-pixel Gaussian
    window with sigma 1.5 and a fixed data range of 1.0. TorchMetrics' border
    handling differs from the authors' zero-padded SSIM implementation.

    Args:
        image_gt: Ground-truth RGB image of shape ``(3, H, W)`` or batch
            of shape ``(N, 3, H, W)``. Must be floating point and normalized
            to [0, 1], with H and W at least 6.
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
    if image_gt.numel() == 0 or min(image_gt.shape[-2:]) < 6:
        raise ValueError("Images must be nonempty with height and width at least 6")
    if isinstance(lambda_coef, bool) or not isinstance(lambda_coef, Real):
        raise TypeError("lambda_coef must be a real number")
    if not 0.0 <= lambda_coef <= 1.0:
        raise ValueError("lambda_coef must be in [0, 1]")

    if image_gt.ndim == 3:
        image_gt = image_gt.unsqueeze(0)
        image_pred = image_pred.unsqueeze(0)

    loss = (1.0 - lambda_coef) * mean_absolute_error(
        preds=image_pred, target=image_gt
    ) + lambda_coef * (1.0 - ssim(preds=image_pred, target=image_gt, data_range=1.0))

    return loss
