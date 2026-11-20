from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import rerun as rr
import torch
from PIL import Image

from gaussian_splatting.config import VisualizerConfig
from gaussian_splatting.data import ColmapDataset, read_image
from gaussian_splatting.model import GaussianSplattingModel


class Visualizer:
    def __init__(
        self,
        spawn: bool = True,
        save: bool = True,
        output_dir: str | Path = "outputs/rerun",
        colmap_point_radius: float = 0.01,
        max_colmap_points: int | None = 1_000_000,
        visualize_camera_images: bool = True,
        max_image_size: int = 256,
        image_opacity: float = 0.75,
        train_camera_color: tuple[int, int, int] = (80, 180, 255),
        test_camera_color: tuple[int, int, int] = (255, 120, 80),
        camera_image_plane_distance: float = 0.4,
        camera_line_width: float = 0.003,
    ) -> None:
        self.spawn = spawn
        self.visualize_camera_images = visualize_camera_images
        self.max_image_size = max_image_size
        self.image_opacity = image_opacity
        self.train_camera_color = train_camera_color
        self.test_camera_color = test_camera_color
        self.camera_image_plane_distance = camera_image_plane_distance
        self.camera_line_width = camera_line_width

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

        if xyz.shape != rgb.shape:
            raise ValueError(
                "Sparse point positions and colors must have the same shape; "
                f"received xyz shape {xyz.shape} and rgb shape {rgb.shape}"
            )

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
            static=True,
        )

    def log_dataset(
        self,
        dataset: ColmapDataset,
        include_sparse_points: bool = True,
    ) -> None:
        """Log a COLMAP dataset's sparse points, cameras, and source images.

        Args:
            dataset: Dataset providing reconstructed points and processed
                PyTorch camera objects.
            include_sparse_points: Whether to log the sparse COLMAP point
                cloud. Disable this when visualizing Gaussians in its place.
        """
        if include_sparse_points and dataset.points3D:
            xyz = np.stack([point["xyz"] for point in dataset.points3D.values()])
            rgb = np.stack([point["rgb"] for point in dataset.points3D.values()])
            self.log_colmap_sparse_points(xyz=xyz, rgb=rgb)

        self._log_dataset_cameras(dataset)

    @torch.no_grad()
    def log_gaussian_model(
        self,
        model: GaussianSplattingModel,
        step: int,
        entity_path: str = "world/gaussians",
    ) -> None:
        """Log the current Gaussian ellipsoids on Rerun's training timeline.

        Gaussian means, axis scales, rotations, degree-zero colors, and
        opacities are detached and copied to CPU before logging. Model quaternions use
        (w, x, y, z) order and are converted to Rerun's (x, y, z, w)
        convention.

        Note:
            Rerun's support for visualizing Gaussian splats is evolving and
            may change between SDK releases. This implementation targets the
            Rerun version pinned by this project and may need revision when
            that dependency is upgraded.

        Args:
            model: Gaussian model whose current state should be visualized.
            step: Training iteration associated with this model state.
            entity_path: Rerun entity path used for the ellipsoids.
        """
        if step < 0:
            raise ValueError("Visualization step must be non-negative")

        model.validate_parameter_shapes()
        quaternions = model.quaternions.detach()
        quaternion_norms = torch.linalg.vector_norm(
            quaternions,
            dim=-1,
            keepdim=True,
        )
        identity = torch.zeros_like(quaternions)
        identity[:, 0] = 1.0
        quaternions = torch.where(
            quaternion_norms > torch.finfo(quaternions.dtype).eps,
            quaternions
            / quaternion_norms.clamp_min(torch.finfo(quaternions.dtype).eps),
            identity,
        )
        quaternions_xyzw = quaternions[:, [1, 2, 3, 0]].cpu().numpy()

        rgb = (
            model.evaluate_base_colors()
            .detach()
            .clamp(0.0, 1.0)
            .mul(255)
            .round()
            .to(torch.uint8)
        )
        alpha = (
            model.opacities.detach().clamp(0.0, 1.0).mul(255).round().to(torch.uint8)
        )
        rgba = torch.cat((rgb, alpha), dim=-1).cpu().numpy()

        rr.set_time("training_step", sequence=step)
        rr.log(
            entity_path,
            rr.Ellipsoids3D(
                centers=model.means.detach().cpu().numpy(),
                half_sizes=model.scales.detach().cpu().numpy(),
                quaternions=quaternions_xyzw,
                colors=rgba,
                fill_mode=rr.components.FillMode.Solid,
            ),
        )

    def _log_dataset_cameras(
        self,
        dataset: ColmapDataset,
    ) -> None:
        """Log the camera poses, intrinsics, and images in a dataset.

        Args:
            dataset: Dataset providing camera objects and source-image paths.

        Raises:
            KeyError: If an image references a missing camera or image path.
            FileNotFoundError: If a source image path does not exist.
        """
        test_image_ids = set(dataset.test_image_ids)
        for image_id in dataset.image_ids:
            split = "test" if image_id in test_image_ids else "train"
            camera_color = (
                self.test_camera_color if split == "test" else self.train_camera_color
            )
            image = dataset.get_registered_image(image_id)
            camera_view = dataset.get_camera(image_id)
            focal_length = [camera_view.fx, camera_view.fy]
            principal_point = [camera_view.cx, camera_view.cy]
            resolution = [camera_view.width, camera_view.height]
            image_data = None

            if self.visualize_camera_images:
                try:
                    image_path = dataset.image_paths[image["name"]]
                except KeyError as error:
                    raise KeyError(
                        f"COLMAP image is absent from dataset paths: {image['name']}"
                    ) from error
                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"COLMAP source image not found: {image_path}"
                    )

                source_image = Image.fromarray(read_image(image_path))
                source_image.thumbnail(
                    (self.max_image_size, self.max_image_size),
                    Image.Resampling.LANCZOS,
                )
                image_data = np.asarray(source_image).copy()

                scale_x = source_image.width / camera_view.width
                scale_y = source_image.height / camera_view.height
                focal_length = [
                    focal_length[0] * scale_x,
                    focal_length[1] * scale_y,
                ]
                principal_point = [
                    principal_point[0] * scale_x,
                    principal_point[1] * scale_y,
                ]
                resolution = [source_image.width, source_image.height]

            entity_path = f"world/cameras/{split}/{image_id}"
            rr.log(
                entity_path,
                rr.Transform3D(
                    translation=camera_view.translation,
                    mat3x3=camera_view.rotation,
                    relation=rr.TransformRelation.ChildFromParent,
                ),
                static=True,
            )
            rr.log(
                entity_path,
                rr.Pinhole(
                    resolution=resolution,
                    focal_length=focal_length,
                    principal_point=principal_point,
                    camera_xyz=rr.ViewCoordinates.RDF,
                    color=camera_color,
                    image_plane_distance=self.camera_image_plane_distance,
                    line_width=self.camera_line_width,
                ),
                static=True,
            )

            if image_data is not None:
                rr.log(
                    f"{entity_path}/image",
                    rr.Image(image_data, opacity=self.image_opacity).compress(
                        jpeg_quality=85
                    ),
                    static=True,
                )


def create_visualizer(config: VisualizerConfig) -> Visualizer:
    return Visualizer(
        spawn=config.spawn,
        save=config.save,
        output_dir=config.output_dir,
        colmap_point_radius=config.colmap_point_radius,
        max_colmap_points=config.max_colmap_points,
        visualize_camera_images=config.visualize_camera_images,
        max_image_size=config.max_image_size,
        image_opacity=config.image_opacity,
        train_camera_color=config.train_camera_color,
        test_camera_color=config.test_camera_color,
        camera_image_plane_distance=config.camera_image_plane_distance,
        camera_line_width=config.camera_line_width,
    )
