from dataclasses import dataclass

import torch

from gaussian_splatting.data.colmap import (
    ColmapCameraRecord,
    ColmapImageRecord,
    camera_params_to_dict,
)
from gaussian_splatting.utils.geometry import quaternion_to_rotation_matrix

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
        rotation: World-to-camera rotation tensor with shape ``(3, 3)``.
        translation: World-to-camera translation tensor with shape ``(3,)``.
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
            camera: Intrinsics record returned by ``read_cameras_binary``.
            image: Pose record returned by ``read_images_binary``.

        Returns:
            Camera containing the COLMAP intrinsics and world-to-camera pose.

        Raises:
            ValueError: If the COLMAP model is not ``PINHOLE`` or
                ``SIMPLE_PINHOLE``. Distorted models must be undistorted before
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
            rotation=torch.as_tensor(
                quaternion_to_rotation_matrix(image["qvec"]),
                dtype=torch.float32,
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
        """Return the 3x4 world-to-image projection matrix ``K [R | t]``."""
        return self.intrinsic_matrix @ self.world_to_camera[:3]

    def project(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project world-space 3D points into image pixels.

        Args:
            points: Tensor of shape ``(N, 3)`` containing world-space points.

        Returns:
            A tuple containing pixel coordinates with shape ``(N, 2)`` and
            camera-space depths with shape ``(N,)``. Points behind the camera
            have non-positive depth. Distortion is not applied.

        Raises:
            ValueError: If ``points`` does not have shape ``(N, 3)``.
        """
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"Expected points shape (N, 3), received {points.shape}")
        if points.device != self.rotation.device:
            raise ValueError(
                "Points and camera must be on the same device; "
                f"received {points.device} and {self.rotation.device}"
            )
        if points.dtype != self.rotation.dtype:
            raise ValueError(
                "Points and camera must have the same dtype; "
                f"received {points.dtype} and {self.rotation.dtype}"
            )

        camera_points = points @ self.rotation.mT + self.translation
        depths = camera_points[:, 2]
        normalized = camera_points[:, :2] / depths[:, None]
        focal_length = points.new_tensor([self.fx, self.fy])
        principal_point = points.new_tensor([self.cx, self.cy])
        pixels = normalized * focal_length + principal_point
        return pixels, depths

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
