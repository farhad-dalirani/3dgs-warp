from datetime import datetime
from pathlib import Path

import numpy as np
import viser
from PIL import Image
from viser.transforms import SO3

from gaussian_splatting.config import VisualizerConfig
from gaussian_splatting.data import ColmapDataset
from gaussian_splatting.data.camera import Camera


class Visualizer:
    """Display a COLMAP dataset in a local Viser scene."""

    def __init__(self, config: VisualizerConfig) -> None:
        """Start a local server for a dataset visualization.

        Args:
            config: Settings for scene display, serving, and export.
        """
        self.config = config
        self.server = viser.ViserServer(host="127.0.0.1", port=config.port)

    @property
    def url(self) -> str:
        """Return the browser URL using the port Viser actually bound."""
        return f"http://{self.server.get_host()}:{self.server.get_port()}"

    def show_dataset(self, dataset: ColmapDataset) -> int:
        """Add the sparse point cloud and split-colored camera frustums.

        Args:
            dataset: Registered cameras, source images, and sparse points.

        Returns:
            Number of sparse points displayed after applying the point limit.
        """
        positions, colors = dataset.get_point_cloud()
        xyz, rgb = positions.numpy(), colors.numpy()
        limit = self.config.max_colmap_points
        if limit is not None and len(xyz) > limit:
            indices = np.random.default_rng(0).choice(len(xyz), limit, replace=False)
            xyz, rgb = xyz[indices], rgb[indices]
        if len(xyz):
            points = self.server.scene.add_point_cloud(
                "/colmap/points",
                points=xyz,
                colors=rgb,
                point_size=2 * self.config.colmap_point_radius,
                point_shape="circle",
            )
            self._add_visibility_toggle("Sparse points", points)

        if dataset.image_ids:
            camera = dataset.get_camera(dataset.image_ids[0])
            self._set_initial_camera(camera, xyz)

        for split, image_ids, color in (
            ("train", dataset.train_image_ids, self.config.train_camera_color),
            ("test", dataset.test_image_ids, self.config.test_camera_color),
        ):
            if not image_ids:
                continue
            group = self.server.scene.add_frame(f"/colmap/{split}", show_axes=False)
            self._add_visibility_toggle(f"{split.title()} cameras", group)
            for image_id in image_ids:
                camera = dataset.get_camera(image_id)
                image = None
                if self.config.visualize_camera_images:
                    record = dataset.get_registered_image(image_id)
                    image = self._thumbnail(dataset.image_paths[record["name"]])

                frustum = self.server.scene.add_camera_frustum(
                    f"/colmap/{split}/{image_id}",
                    fov=float(camera.fov[1]),
                    aspect=camera.width / camera.height,
                    scale=self.config.camera_image_plane_distance,
                    thickness=self.config.camera_line_width,
                    color=color,
                    wxyz=SO3.from_matrix(camera.rotation.mT.numpy()).wxyz,
                    position=camera.camera_center.numpy(),
                    image=image,
                    jpeg_quality=85,
                )
                frustum.on_click(self._jump_to_camera)
        return len(xyz)

    def _set_initial_camera(self, camera: Camera, points: np.ndarray) -> None:
        """Start in a registered camera with an orbit target in front of it."""
        position = camera.camera_center.numpy()
        rotation = camera.rotation.numpy()
        distance = (
            np.linalg.norm(np.median(points, axis=0) - position) if len(points) else 1.0
        )
        self.server.scene.set_up_direction(-rotation[1])
        initial = self.server.initial_camera
        initial.position = position
        initial.look_at = position + max(float(distance), 0.01) * rotation[2]
        initial.fov = float(camera.fov[1])

    def _thumbnail(self, path: Path) -> np.ndarray:
        """Read a bounded-size source image with the configured opacity."""
        max_size = self.config.max_image_size
        with Image.open(path) as source:
            source.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            image = source.convert("RGB")
        if self.config.image_opacity < 1.0:
            image.putalpha(round(255 * self.config.image_opacity))
        return np.asarray(image)

    def _add_visibility_toggle(self, label: str, node: viser.SceneNodeHandle) -> None:
        """Add a checkbox that controls a scene node and its descendants."""
        checkbox = self.server.gui.add_checkbox(label, initial_value=True)

        @checkbox.on_update
        def update_visibility(event: viser.GuiEvent[viser.GuiCheckboxHandle]) -> None:
            node.visible = event.target.value

    @staticmethod
    def _jump_to_camera(
        event: viser.SceneNodePointerEvent[viser.CameraFrustumHandle],
    ) -> None:
        """Move the clicking client's view to the selected camera pose."""
        with event.client.atomic():
            camera = event.client.camera
            camera.position = event.target.position
            camera.wxyz = event.target.wxyz
            camera.fov = event.target.fov

    def save_html(self) -> Path:
        """Write a standalone scene snapshot and return the file path."""
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        destination = output_dir / f"dataset_{timestamp}.html"
        destination.write_text(self.server.scene.as_html(), encoding="utf-8")
        return destination

    def wait(self) -> None:
        """Keep serving the live scene until interrupted."""
        self.server.sleep_forever()

    def close(self) -> None:
        """Stop the local server and release its resources."""
        self.server.stop()


def create_visualizer(config: VisualizerConfig) -> Visualizer:
    """Create a local Viser visualizer using the supplied settings."""
    return Visualizer(config)
