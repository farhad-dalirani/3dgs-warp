import torch

from gaussian_splatting.renderer.kernels import rasterize_warp


class RasterizerFunction(torch.autograd.Function):
    """Connect the Warp rasterizer to PyTorch's autograd graph."""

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
        ctx.image_width = image_width
        ctx.image_height = image_height
        ctx.tile_size = tile_size
        ctx.minimum_alpha = minimum_alpha
        ctx.maximum_alpha = maximum_alpha
        ctx.minimum_transmittance = minimum_transmittance
        ctx.gaussian_chunk_size = gaussian_chunk_size
        ctx.pixel_batch_size = pixel_batch_size
        return canvas

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        # The final two saved tensors hold final transmittance and the 1-based
        # last contributor position within each pixel's tile range.
        # Launch the manual Warp backward kernel with grad_output and the saved
        # inputs. Return one entry per forward argument, in the same order.
        # Only means, conics, colors, and opacities receive gradients.
        raise NotImplementedError("The Warp rasterizer backward pass is pending")
