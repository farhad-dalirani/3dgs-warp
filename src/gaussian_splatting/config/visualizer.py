from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VisualizerConfig:
    """Settings for the live COLMAP viewer and optional HTML export."""

    spawn: bool = True
    save: bool = True
    output_dir: str | Path = "outputs/viser"
    port: int = 8080
    colmap_point_radius: float = 0.01
    max_colmap_points: int | None = 1_000_000
    visualize_camera_images: bool = True
    max_image_size: int = 256
    image_opacity: float = 0.75
    train_camera_color: tuple[int, int, int] = (80, 180, 255)
    test_camera_color: tuple[int, int, int] = (255, 120, 80)
    camera_image_plane_distance: float = 0.4
    camera_line_width: float = 0.003
