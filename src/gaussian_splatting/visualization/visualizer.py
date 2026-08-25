from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import rerun as rr
from PIL import Image

from gaussian_splatting.config import VisualizerConfig
from gaussian_splatting.data.colmap import camera_params_to_dict


def _quaternion_to_rotation_matrix(qvec: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = qvec / np.linalg.norm(qvec)
    return np.array(
        [
            [
                1 - 2 * (qy**2 + qz**2),
                2 * (qx * qy - qw * qz),
                2 * (qx * qz + qw * qy),
            ],
            [
                2 * (qx * qy + qw * qz),
                1 - 2 * (qx**2 + qz**2),
                2 * (qy * qz - qw * qx),
            ],
            [
                2 * (qx * qz - qw * qy),
                2 * (qy * qz + qw * qx),
                1 - 2 * (qx**2 + qy**2),
            ],
        ],
        dtype=np.float64,
    )


class Visualizer:

    def __init__(
        self,
        spawn: bool = True,
        save: bool = True,
        output_dir: str | Path = "outputs/rerun",
        colmap_point_radius: float = 0.01,
        max_colmap_points: int | None = 1_000_000,
        max_image_size: int = 256,
        image_opacity: float = 0.75,
    ) -> None:
        self.spawn = spawn
        self.max_image_size = max_image_size
        self.image_opacity = image_opacity

        # Initiate Rerun and persist every visualization in a unique recording.
        rr.init("3DGaussianSplatting", spawn=self.spawn)
        self.recording_path: Path | None = None
        sinks = []

        if self.spawn:
            sinks.append(rr.GrpcSink())

        if save:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self.recording_path = output_dir / f"run_{run_id}_{uuid4().hex[:8]}.rrd"
            sinks.append(rr.FileSink(self.recording_path))

        if sinks:
            rr.set_sinks(*sinks)

        # Configs related to visualization of COLMAP structure from motion (sfm)
        self.colmap_point_radius = colmap_point_radius
        self.max_colmap_points = max_colmap_points

    def log_colmap_sparse_points(self, xyz: np.ndarray, rgb: np.ndarray) -> None:

        assert (
            xyz.shape == rgb.shape
        ), "Input pointcloud and its corresponding color should have same shape."

        if self.max_colmap_points is not None and len(xyz) > self.max_colmap_points:
            idx = np.random.choice(
                len(xyz),
                self.max_colmap_points,
                replace=False,
            )
            xyz_vis = xyz[idx]
            rgb_vis = rgb[idx]
        else:
            xyz_vis = xyz
            rgb_vis = rgb

        rr.log(
            "world/colmap_points",
            rr.Points3D(
                positions=xyz_vis,
                colors=rgb_vis,
                radii=self.colmap_point_radius,
            ),
        )

    def log_colmap_camera_poses(
        self,
        cameras: dict,
        images: dict,
        images_root_dir: str | Path | None = None,
    ) -> None:
        """Log COLMAP camera poses, intrinsics, and optional source images.

        Args:
            cameras: Camera intrinsics returned by ``read_cameras_binary``.
            images: Registered images and poses returned by
                ``read_images_binary``.
            images_root_dir: Optional directory containing the source images.
                Image names stored by COLMAP are resolved relative to this
                directory and attached to their camera frustums.
        Raises:
            KeyError: If an image references a camera ID absent from
                ``cameras``.
            FileNotFoundError: If a configured source image does not exist.
        """
        images_root = Path(images_root_dir) if images_root_dir is not None else None

        for image_id, image in images.items():
            camera = cameras[image["camera_id"]]
            named_params = camera_params_to_dict(camera)
            if "f" in named_params:
                focal_length = [named_params["f"], named_params["f"]]
            else:
                focal_length = [named_params["fx"], named_params["fy"]]
            principal_point = [named_params["cx"], named_params["cy"]]
            resolution = [camera["width"], camera["height"]]
            image_data = None

            if images_root is not None:
                image_path = images_root / image["name"]
                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"COLMAP source image not found: {image_path}"
                    )

                with Image.open(image_path) as source_image:
                    source_image.thumbnail(
                        (self.max_image_size, self.max_image_size),
                        Image.Resampling.LANCZOS,
                    )
                    thumbnail = source_image.convert("RGB")
                    image_data = np.asarray(thumbnail).copy()

                scale_x = thumbnail.width / camera["width"]
                scale_y = thumbnail.height / camera["height"]
                focal_length = [
                    focal_length[0] * scale_x,
                    focal_length[1] * scale_y,
                ]
                principal_point = [
                    principal_point[0] * scale_x,
                    principal_point[1] * scale_y,
                ]
                resolution = [thumbnail.width, thumbnail.height]

            entity_path = f"world/cameras/{image_id}"
            rotation = _quaternion_to_rotation_matrix(image["qvec"])
            rr.log(
                entity_path,
                rr.Transform3D(
                    translation=image["tvec"],
                    mat3x3=rotation,
                    from_parent=True,
                ),
            )
            rr.log(
                entity_path,
                rr.Pinhole(
                    resolution=resolution,
                    focal_length=focal_length,
                    principal_point=principal_point,
                    camera_xyz=rr.ViewCoordinates.RDF,
                ),
            )

            if image_data is not None:
                rr.log(
                    f"{entity_path}/image",
                    rr.Image(image_data, opacity=self.image_opacity).compress(
                        jpeg_quality=85
                    ),
                )


def create_visualizer(config: VisualizerConfig) -> Visualizer:
    return Visualizer(
        spawn=config.spawn,
        save=config.save,
        output_dir=config.output_dir,
        colmap_point_radius=config.colmap_point_radius,
        max_colmap_points=config.max_colmap_points,
        max_image_size=config.max_image_size,
        image_opacity=config.image_opacity,
    )
