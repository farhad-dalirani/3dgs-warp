from dataclasses import dataclass

import numpy as np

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
        rotation: World-to-camera rotation matrix of shape ``(3, 3)``.
        translation: World-to-camera translation vector of shape ``(3,)``.
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    rotation: np.ndarray
    translation: np.ndarray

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
            rotation=quaternion_to_rotation_matrix(image["qvec"]),
            translation=np.asarray(image["tvec"], dtype=np.float64),
        )

    @property
    def intrinsic_matrix(self) -> np.ndarray:
        """Return the 3x3 camera intrinsic matrix."""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def world_to_camera(self) -> np.ndarray:
        """Return the 4x4 homogeneous world-to-camera transform."""
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = self.rotation
        transform[:3, 3] = self.translation
        return transform

    @property
    def camera_to_world(self) -> np.ndarray:
        """Return the 4x4 homogeneous camera-to-world transform."""
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = self.rotation.T
        transform[:3, 3] = self.camera_center
        return transform

    @property
    def camera_center(self) -> np.ndarray:
        """Return the camera center in world coordinates."""
        return -(self.rotation.T @ self.translation)

    @property
    def projection_matrix(self) -> np.ndarray:
        """Return the 3x4 world-to-image projection matrix ``K [R | t]``."""
        return self.intrinsic_matrix @ self.world_to_camera[:3]

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project world-space 3D points into image pixels.

        Args:
            points: Array of shape ``(N, 3)`` containing world-space points.

        Returns:
            A tuple containing pixel coordinates with shape ``(N, 2)`` and
            camera-space depths with shape ``(N,)``. Points behind the camera
            have non-positive depth. Distortion is not applied.

        Raises:
            ValueError: If ``points`` does not have shape ``(N, 3)``.
        """
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"Expected points shape (N, 3), received {points.shape}")

        camera_points = points @ self.rotation.T + self.translation
        depths = camera_points[:, 2]
        normalized = camera_points[:, :2] / depths[:, None]
        pixels = normalized * np.array([self.fx, self.fy]) + np.array(
            [self.cx, self.cy]
        )
        return pixels, depths
