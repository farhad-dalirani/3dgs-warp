from typing import TypedDict

import numpy as np


class ColmapCameraRecord(TypedDict):
    """Raw camera intrinsics read from a COLMAP sparse model.

    Attributes:
        model: COLMAP camera-model name, such as ``"PINHOLE"``.
        width: Image width in pixels.
        height: Image height in pixels.
        params: One-dimensional camera parameter array in the order defined by
            ``model``. For example, PINHOLE stores ``fx, fy, cx, cy``.
    """

    model: str
    width: int
    height: int
    params: np.ndarray


class ColmapImageRecord(TypedDict):
    """Raw registered-image pose and observations from COLMAP.

    Attributes:
        qvec: World-to-camera rotation as a quaternion with shape ``(4,)`` in
            ``(qw, qx, qy, qz)`` order.
        tvec: World-to-camera translation vector with shape ``(3,)``.
        camera_id: ID of the corresponding :class:`ColmapCameraRecord`.
        name: Image filename relative to the dataset's image directory.
        xys: Observed two-dimensional feature positions with shape ``(N, 2)``.
        point3D_ids: COLMAP 3D point ID associated with each feature in
            ``xys``. A value of ``-1`` means the feature has no reconstructed
            3D point.
    """

    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str
    xys: np.ndarray
    point3D_ids: np.ndarray


class ColmapPoint3DRecord(TypedDict):
    """Raw sparse point and track information from COLMAP.

    Attributes:
        xyz: Point position in COLMAP world coordinates with shape ``(3,)``.
        rgb: Red, green, and blue values with shape ``(3,)`` in the range
            0--255.
        error: Mean reprojection error in pixels over all observations.
        image_ids: IDs of registered images that observe this point, with
            shape ``(N,)``.
        point2D_idxs: Index of the corresponding 2D feature within each image
            in ``image_ids``, with shape ``(N,)``.
    """

    xyz: np.ndarray
    rgb: np.ndarray
    error: float
    image_ids: np.ndarray
    point2D_idxs: np.ndarray
