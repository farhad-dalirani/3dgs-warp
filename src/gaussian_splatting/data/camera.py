from dataclasses import dataclass, replace

import torch

from gaussian_splatting.data.colmap import (
    ColmapCameraRecord,
    ColmapImageRecord,
    camera_params_to_dict,
)
from gaussian_splatting.utils.geometry import (
    project_camera_points_to_pixels,
    project_world_points_to_pixels,
    quaternion_to_rotation_matrix,
    transform_world_points_to_camera,
)
from gaussian_splatting.utils.tiles import tile_grid_size

SUPPORTED_PINHOLE_MODELS = frozenset({"PINHOLE", "SIMPLE_PINHOLE"})


@dataclass(frozen=True)
class Camera:
    """Pinhole camera with intrinsics and a world-to-camera pose.

    Attributes:
        width: Image width in pixels.
        height: Image height in pixels.
        fx: Horizontal focal length in pixels.
        fy: Vertical focal length in pixels.
        cx: Principal-point x coordinate in pixels.
        cy: Principal-point y coordinate in pixels.
        rotation: World-to-camera rotation tensor with shape (3, 3).
        translation: World-to-camera translation tensor with shape (3,).
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    rotation: torch.Tensor
    translation: torch.Tensor

    @classmethod
    def from_colmap(
        cls,
        camera: ColmapCameraRecord,
        image: ColmapImageRecord,
    ) -> "Camera":
        """Create a camera from COLMAP camera and registered-image records.

        Args:
            camera: Intrinsics record returned by read_cameras_binary.
            image: Pose record returned by read_images_binary.

        Returns:
            Camera containing the COLMAP intrinsics and world-to-camera pose.

        Raises:
            ValueError: If the COLMAP model is not PINHOLE or
                SIMPLE_PINHOLE. Distorted models must be undistorted before
                they can use this camera representation.
        """
        model = camera["model"]
        if model not in SUPPORTED_PINHOLE_MODELS:
            raise ValueError(
                f"Unsupported COLMAP camera model: {model}. "
                "Expected PINHOLE or SIMPLE_PINHOLE; undistort the images first."
            )

        params = camera_params_to_dict(camera)
        fx = params.get("f", params.get("fx"))
        fy = params.get("f", params.get("fy"))
        if fx is None or fy is None:
            raise ValueError(f"Camera model has no focal length: {model}")

        return cls(
            width=int(camera["width"]),
            height=int(camera["height"]),
            fx=fx,
            fy=fy,
            cx=params["cx"],
            cy=params["cy"],
            rotation=quaternion_to_rotation_matrix(
                torch.as_tensor(image["qvec"], dtype=torch.float32)
            ),
            translation=torch.as_tensor(image["tvec"], dtype=torch.float32),
        )

    @property
    def intrinsic_matrix(self) -> torch.Tensor:
        """Return the 3x3 camera intrinsic matrix."""
        return self.rotation.new_tensor(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
        )

    @property
    def focal_length(self) -> torch.Tensor:
        """Return focal lengths (fx, fy) in pixels."""
        return self.rotation.new_tensor([self.fx, self.fy])

    @property
    def principal_point(self) -> torch.Tensor:
        """Return principal-point coordinates (cx, cy) in pixels."""
        return self.rotation.new_tensor([self.cx, self.cy])

    def resized(self, width: int, height: int) -> "Camera":
        """Scale the pixel intrinsics to a new image grid.

        Args:
            width: New image width in pixels.
            height: New image height in pixels.

        Returns:
            Camera with the same pose and rescaled focal lengths and principal point.
        """
        scale_x = width / self.width
        scale_y = height / self.height
        return replace(
            self,
            width=width,
            height=height,
            fx=self.fx * scale_x,
            fy=self.fy * scale_y,
            cx=self.cx * scale_x,
            cy=self.cy * scale_y,
        )

    def tile_grid_size(self, tile_size: int) -> tuple[int, int]:
        """Return the number of tile columns and rows covering the image.

        Partial tiles along the right and bottom image boundaries are included.

        Args:
            tile_size: Width and height of each square tile in pixels.

        Returns:
            (tile_count_x, tile_count_y), where tile_count_x is the
            number of columns and tile_count_y is the number of rows.

        Raises:
            TypeError: If tile_size is not an integer.
            ValueError: If tile_size is not positive.
        """
        return tile_grid_size(self.width, self.height, tile_size)

    @property
    def tan_half_fov(self) -> torch.Tensor:
        """Return tangents of the horizontal and vertical half fields of view.

        Returns:
            Tensor (tan(fov_x / 2), tan(fov_y / 2)) with shape (2,),
            using the camera tensor device and dtype.
        """
        return self.rotation.new_tensor(
            [self.width / (2.0 * self.fx), self.height / (2.0 * self.fy)]
        )

    @property
    def fov(self) -> torch.Tensor:
        """Return horizontal and vertical fields of view in radians.

        Returns:
            Tensor (fov_x, fov_y) with shape (2,), using the camera
            tensor device and dtype.
        """
        return 2.0 * torch.atan(self.tan_half_fov)

    @property
    def world_to_camera(self) -> torch.Tensor:
        """Return the 4x4 homogeneous world-to-camera transform."""
        transform = torch.eye(
            4,
            dtype=self.rotation.dtype,
            device=self.rotation.device,
        )
        transform[:3, :3] = self.rotation
        transform[:3, 3] = self.translation
        return transform

    @property
    def camera_to_world(self) -> torch.Tensor:
        """Return the 4x4 homogeneous camera-to-world transform."""
        transform = torch.eye(
            4,
            dtype=self.rotation.dtype,
            device=self.rotation.device,
        )
        transform[:3, :3] = self.rotation.mT
        transform[:3, 3] = self.camera_center
        return transform

    @property
    def camera_center(self) -> torch.Tensor:
        """Return the camera center in world coordinates."""
        return -(self.rotation.mT @ self.translation)

    @property
    def projection_matrix(self) -> torch.Tensor:
        """Return the 3x4 world-to-image projection matrix K [R | t]."""
        return self.intrinsic_matrix @ self.world_to_camera[:3]

    def transform_world_points_to_camera(self, points_w: torch.Tensor) -> torch.Tensor:
        """Express world-space points in this camera's coordinate frame.

        Args:
            points_w: World-space Cartesian coordinates with shape (N, 3).

        Returns:
            Camera-space coordinates with shape (N, 3). Their third
            component is signed camera-space depth.

        Raises:
            ValueError: If points_w does not have shape (N, 3) or does
                not share the camera's device and dtype.
        """
        return transform_world_points_to_camera(
            points_w,
            self.rotation,
            self.translation,
        )

    def project_camera_points_to_pixels(
        self,
        points_c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project camera-space points into pixels using this camera's intrinsics.

        Lens distortion and image-bound clipping are not applied.

        Args:
            points_c: Camera-space coordinates (x, y, z) with shape
                (N, 3).

        Returns:
            A tuple of pixel coordinates (u, v) with shape (N, 2) and
            signed depths z with shape (N,). Points at zero depth
            produce non-finite pixel coordinates.

        Raises:
            ValueError: If points_c does not have shape (N, 3).
        """
        return project_camera_points_to_pixels(
            points_c,
            self.focal_length,
            self.principal_point,
        )

    def project_world_points_to_pixels(
        self,
        points_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project world-space 3D points into image pixels.

        Args:
            points_w: Tensor of shape (N, 3) containing world-space points
                (x, y, z).

        Returns:
            A tuple containing pixel coordinates with shape (N, 2) and
            camera-space depths with shape (N,). Points behind the camera
            have non-positive depth. Distortion is not applied.

        Raises:
            ValueError: If points_w does not have shape (N, 3).
        """
        return project_world_points_to_pixels(
            points_w,
            self.rotation,
            self.translation,
            self.focal_length,
            self.principal_point,
        )

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> "Camera":
        """Return a camera with its tensors moved to a device or dtype."""
        return Camera(
            width=self.width,
            height=self.height,
            fx=self.fx,
            fy=self.fy,
            cx=self.cx,
            cy=self.cy,
            rotation=self.rotation.to(device=device, dtype=dtype),
            translation=self.translation.to(device=device, dtype=dtype),
        )

    def to_state(self) -> dict[str, object]:
        """Return a portable CPU representation of this camera.

        The returned dictionary contains only primitive values and tensors, so
        it can be included in a torch.save artifact loaded with
        weights_only=True.
        """
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "rotation": self.rotation.detach().cpu(),
            "translation": self.translation.detach().cpu(),
        }

    @classmethod
    def from_state(
        cls,
        state: object,
        device: torch.device | str = "cpu",
        dtype: torch.dtype | None = None,
    ) -> "Camera":
        """Construct a camera from the representation returned by to_state.

        Args:
            state: Saved camera dictionary.
            device: Destination device for pose tensors.
            dtype: Optional destination dtype for pose tensors. When omitted,
                their saved dtype is retained.

        Raises:
            ValueError: If required fields are missing or pose values are not
                tensors.
        """
        if not isinstance(state, dict):
            raise ValueError("Saved camera must contain a dictionary")
        required = (
            "width",
            "height",
            "fx",
            "fy",
            "cx",
            "cy",
            "rotation",
            "translation",
        )
        if any(name not in state for name in required):
            raise ValueError("Saved camera is missing required fields")
        rotation = state["rotation"]
        translation = state["translation"]
        if not isinstance(rotation, torch.Tensor) or not isinstance(
            translation, torch.Tensor
        ):
            raise ValueError("Saved camera rotation and translation must be tensors")
        return cls(
            width=int(state["width"]),
            height=int(state["height"]),
            fx=float(state["fx"]),
            fy=float(state["fy"]),
            cx=float(state["cx"]),
            cy=float(state["cy"]),
            rotation=rotation.to(device=device, dtype=dtype),
            translation=translation.to(device=device, dtype=dtype),
        )
