from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VisualizerConfig:
    spawn: bool = True
    save: bool = True
    output_dir: str | Path = "outputs/rerun"
    colmap_point_radius: float = 0.01
    max_colmap_points: int | None = 1_000_000
    visualize_camera_images: bool = True
    max_image_size: int = 256
    image_opacity: float = 0.75
