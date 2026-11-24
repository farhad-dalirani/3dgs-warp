import math

import torch

from gaussian_splatting.config import OptimizationConfig
from gaussian_splatting.data.camera import Camera
from gaussian_splatting.model import GaussianSplattingModel
from gaussian_splatting.renderer.renderer import ScreenSpaceStats
from gaussian_splatting.training.optimizer_state import replace_gaussian_rows
from gaussian_splatting.training.pruning import retained_mask
from gaussian_splatting.utils.geometry import quaternion_to_rotation_matrix


class DensityStatistics:
    """Accumulate per-Gaussian gradients, observations, and pixel radii."""

    def __init__(self, model: GaussianSplattingModel) -> None:
        """Initialize zeroed statistics on the model's device and dtype.

        Args:
            model: Gaussian model whose current rows index the statistics.
        """
        self.gradient_sum = model.means.new_zeros(model.num_gaussians)
        self.observations = torch.zeros_like(self.gradient_sum)
        self.max_radii_px = torch.zeros_like(self.gradient_sum)

    @torch.no_grad()
    def accumulate(self, stats: ScreenSpaceStats, camera: Camera) -> None:
        """Update gradient sums, observation counts, and maximum pixel radii.

        Each Gaussian with tile coverage counts as one observation. When
        projected-mean gradients are available, convert them from pixel to
        normalized screen coordinates before adding their magnitudes.

        Args:
            stats: Screen-space data from the render, including retained
                projected-mean gradients after backpropagation.
            camera: Camera used for the render, providing viewport dimensions.
        """
        ids = stats.gaussian_ids
        grad_px = stats.means_px.grad
        if grad_px is not None:
            # Convert dL/dpixel to dL/dNDC, matching the reference threshold.
            viewport_scale = grad_px.new_tensor((camera.width, camera.height)) / 2
            grad_ndc = grad_px[stats.visible_rows] * viewport_scale
            self.gradient_sum[ids] += torch.linalg.vector_norm(grad_ndc, dim=1)
        self.observations[ids] += 1
        self.max_radii_px[ids] = torch.maximum(self.max_radii_px[ids], stats.radii_px)


@torch.no_grad()
def densify_and_prune(
    model: GaussianSplattingModel,
    optimizer: torch.optim.Adam,
    stats: DensityStatistics,
    config: OptimizationConfig,
    scene_extent: float,
    iteration: int,
    generator: torch.Generator,
) -> None:
    """Clone small high-gradient splats, split large ones, and prune.

    Each split replaces its parent with two samples from the parent Gaussian,
    with their scales divided by 1.6. Pruning always checks opacity and also
    checks size after the first scheduled opacity reset. The caller must
    start a new statistics window after this update.

    Args:
        model: Trained Gaussian parameters to update in place.
        optimizer: Adam associated with the model.
        stats: Accumulated observations for the current model rows.
        config: Scale and gradient thresholds and the opacity reset schedule.
        scene_extent: Radius of the training scene in world units.
        iteration: One-based training iteration.
        generator: Generator on the model device for split sampling.
    """
    average_gradient = stats.gradient_sum / stats.observations.clamp_min(1)
    selected = torch.isfinite(average_gradient) & (
        average_gradient >= config.densify_grad_threshold
    )
    small = model.scales.amax(dim=1) <= config.percent_dense * scene_extent
    split_mask = selected & ~small
    prune_large = iteration > config.opacity_reset_interval
    retained = retained_mask(
        model.opacity_logits,
        model.log_scales,
        scene_extent,
        stats.max_radii_px if config.screen_space_pruning else None,
        prune_large=prune_large,
    )
    clone_ids = (selected & small & retained).nonzero(as_tuple=True)[0]
    retained_ids = (retained & ~split_mask).nonzero(as_tuple=True)[0]

    # Split parents are replaced even if they exceed the size limit. Test
    # the children's reduced scale separately. Their radii are unobserved.
    split_ids = split_mask.nonzero(as_tuple=True)[0]
    split_log_scales = model.log_scales[split_ids] - math.log(1.6)
    keep_split = retained_mask(
        model.opacity_logits[split_ids],
        split_log_scales,
        scene_extent,
        None,
        prune_large=prune_large,
    )
    split_ids = split_ids[keep_split]
    split_log_scales = split_log_scales[keep_split]
    if (
        clone_ids.numel() == 0
        and split_ids.numel() == 0
        and retained_ids.numel() == model.num_gaussians
    ):
        return

    split_ids = split_ids.repeat(2)
    parent_ids = torch.cat((clone_ids, split_ids))
    children = {
        name: parameter[parent_ids] for name, parameter in model.named_parameters()
    }
    if split_ids.numel():
        scales = model.scales[split_ids]
        offsets = (
            torch.randn(
                scales.shape,
                dtype=scales.dtype,
                device=scales.device,
                generator=generator,
            )
            * scales
        )
        rotations = quaternion_to_rotation_matrix(
            model.quaternions[split_ids], validate_values=not model.means.is_cuda
        )
        children["means"][clone_ids.numel() :] += (
            rotations @ offsets.unsqueeze(-1)
        ).squeeze(-1)
        children["log_scales"][clone_ids.numel() :] = split_log_scales.repeat(2, 1)

    replace_gaussian_rows(model, optimizer, retained_ids, children)
