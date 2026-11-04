from gaussian_splatting.config import RendererConfig
from gaussian_splatting.renderer.culling import Culling
from gaussian_splatting.renderer.renderer import Renderer


def create_culling(config: RendererConfig | None = None) -> Culling:
    """Create culling operations from renderer configuration.

    Args:
        config: Renderer controls. Defaults to ``RendererConfig()``.

    Returns:
        Culling operations initialized with the configured near-camera and
        determinant thresholds.
    """
    config = config or RendererConfig()
    return Culling(
        near_camera_threshold=config.near_camera_threshold,
        determinant_epsilon=config.determinant_epsilon,
    )


def create_renderer(config: RendererConfig | None = None) -> Renderer:
    """Create a renderer and its components from renderer configuration.

    Args:
        config: Renderer controls. Defaults to ``RendererConfig()``.

    Returns:
        A renderer containing culling operations initialized from ``config``.
    """
    config = config if config is not None else RendererConfig()
    return Renderer(
        culling=create_culling(config),
        guard_band_factor=config.guard_band_factor,
        minimum_variance_px=config.minimum_variance_px,
        tile_size=config.tile_size,
        gaussian_chunk_size=config.gaussian_chunk_size,
        pixel_batch_size=config.pixel_batch_size,
        minimum_alpha=config.minimum_alpha,
        maximum_alpha=config.maximum_alpha,
        minimum_transmittance=config.minimum_transmittance,
    )
