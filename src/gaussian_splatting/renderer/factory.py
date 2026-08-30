from gaussian_splatting.config import RendererConfig
from gaussian_splatting.renderer.culling import Culling


def create_culling(config: RendererConfig | None = None) -> Culling:
    """Create culling operations from renderer configuration.

    Args:
        config: Renderer controls. Defaults to ``RendererConfig()``.

    Returns:
        Culling operations initialized with the configured near-camera
        threshold.
    """
    config = config or RendererConfig()
    return Culling(near_camera_threshold=config.near_camera_threshold)
