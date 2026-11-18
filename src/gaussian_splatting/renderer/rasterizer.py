import torch
from torch.autograd.function import once_differentiable

from gaussian_splatting.renderer.kernels import rasterize_warp, rasterize_warp_backward


class RasterizerFunction(torch.autograd.Function):
    """
    Rasterize tile-sorted Gaussians with first-order PyTorch gradients.
    """

    @staticmethod
    def forward(
        ctx,
        image_width: int,
        image_height: int,
        tile_size: int,
        tile_ranges: torch.Tensor,
        sorted_means_px: torch.Tensor,
        sorted_conics: torch.Tensor,
        sorted_colors: torch.Tensor,
        sorted_opacities: torch.Tensor,
        minimum_alpha: float,
        maximum_alpha: float,
        minimum_transmittance: float,
        gaussian_chunk_size: int,
        pixel_batch_size: int,
    ) -> torch.Tensor:
        """Render an RGB image and save per-pixel state for backpropagation.

        Args:
            ctx: PyTorch autograd context for saving inputs and forward state.
            image_width: Output image width in pixels.
            image_height: Output image height in pixels.
            tile_size: Width and height of each square image tile in pixels.
            tile_ranges: Int64 tensor with shape (T, 2) of half-open ranges
                into the sorted overlap rows for the T image tiles.
            sorted_means_px: Float32 projected centers with shape (M, 2).
            sorted_conics: Float32 packed inverse covariance coefficients
                (A, B, C) with shape (M, 3).
            sorted_colors: Float32 RGB colors with shape (M, 3).
            sorted_opacities: Float32 activated opacities with shape (M, 1).
            minimum_alpha: Smallest alpha retained for blending.
            maximum_alpha: Upper bound applied to alpha before blending.
            minimum_transmittance: Cutoff below which a candidate contribution
                ends blending for the pixel.
            gaussian_chunk_size: Number of Gaussians evaluated per Warp batch.
            pixel_batch_size: Number of pixels per Warp batch and CUDA threads
                per block.

        Returns:
            A float32 black-background RGB tensor with shape
            (3, image_height, image_width) on the input device.

        Note:
            M counts Gaussian-tile overlaps. Rows are grouped by tile and
            ordered front to back. When an input needs gradients, the context
            saves each pixel's final transmittance and last contributor.
        """
        backward_buffers = None
        if any(ctx.needs_input_grad):
            shape = (image_height, image_width)
            backward_buffers = (
                sorted_means_px.new_empty(shape, dtype=torch.float32),
                sorted_means_px.new_empty(shape, dtype=torch.int32),
            )

        canvas = rasterize_warp(
            image_width,
            image_height,
            tile_size,
            tile_ranges,
            sorted_means_px,
            sorted_conics,
            sorted_colors,
            sorted_opacities,
            minimum_alpha,
            maximum_alpha,
            minimum_transmittance,
            gaussian_chunk_size=gaussian_chunk_size,
            pixel_batch_size=pixel_batch_size,
            backward_buffers=backward_buffers,
        )

        if backward_buffers is not None:
            ctx.save_for_backward(
                tile_ranges,
                sorted_means_px,
                sorted_conics,
                sorted_colors,
                sorted_opacities,
                *backward_buffers,
            )
        ctx.tile_size = tile_size
        ctx.minimum_alpha = minimum_alpha
        ctx.maximum_alpha = maximum_alpha
        return canvas

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        """Compute first-order gradients for the sorted Gaussian attributes.

        Args:
            ctx: PyTorch autograd context holding the saved inputs and
                per-pixel forward state.
            grad_output: Upstream RGB gradient with shape
                (3, image_height, image_width).

        Returns:
            A 13-element tuple in forward argument order, excluding ctx.
            The entries for means, conics, colors, and opacities are tensors
            shaped like their inputs when gradients are required. All other
            entries are None.
        """
        gradients = rasterize_warp_backward(
            grad_output,
            *ctx.saved_tensors,
            tile_size=ctx.tile_size,
            minimum_alpha=ctx.minimum_alpha,
            maximum_alpha=ctx.maximum_alpha,
        )
        attribute_gradients = tuple(
            gradient if needed else None
            for gradient, needed in zip(
                gradients, ctx.needs_input_grad[4:8], strict=True
            )
        )
        return (
            None,
            None,
            None,
            None,
            *attribute_gradients,
            None,
            None,
            None,
            None,
            None,
        )
