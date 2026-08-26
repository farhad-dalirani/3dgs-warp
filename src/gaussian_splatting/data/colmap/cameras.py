from pathlib import Path

import numpy as np

from gaussian_splatting.data.colmap._binary import read_next_bytes
from gaussian_splatting.data.colmap.types import ColmapCameraRecord

COLMAP_CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}

COLMAP_CAMERA_PARAM_NAMES = {
    "SIMPLE_PINHOLE": ("f", "cx", "cy"),
    "PINHOLE": ("fx", "fy", "cx", "cy"),
    "SIMPLE_RADIAL": ("f", "cx", "cy", "k"),
    "RADIAL": ("f", "cx", "cy", "k1", "k2"),
    "OPENCV": ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"),
    "OPENCV_FISHEYE": ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"),
    "FULL_OPENCV": (
        "fx",
        "fy",
        "cx",
        "cy",
        "k1",
        "k2",
        "p1",
        "p2",
        "k3",
        "k4",
        "k5",
        "k6",
    ),
    "FOV": ("fx", "fy", "cx", "cy", "omega"),
    "SIMPLE_RADIAL_FISHEYE": ("f", "cx", "cy", "k"),
    "RADIAL_FISHEYE": ("f", "cx", "cy", "k1", "k2"),
    "THIN_PRISM_FISHEYE": (
        "fx",
        "fy",
        "cx",
        "cy",
        "k1",
        "k2",
        "p1",
        "p2",
        "k3",
        "k4",
        "sx1",
        "sy1",
    ),
}


def read_cameras_binary(path: str | Path) -> dict[int, ColmapCameraRecord]:
    """Read camera intrinsics from a COLMAP binary model file.

    Args:
        path: Path to the COLMAP ``cameras.bin`` file.

    Returns:
        A dictionary keyed by integer camera ID. Each value contains:

        - ``model``: COLMAP camera-model name, such as ``"PINHOLE"``.
        - ``width``: Image width in pixels.
        - ``height``: Image height in pixels.
        - ``params``: One-dimensional ``float64`` array of intrinsic and
          distortion parameters in COLMAP model order. For example, PINHOLE
          stores ``[fx, fy, cx, cy]``, where focal lengths and principal-point
          coordinates are measured in pixels.

        Multiple images may reference the same camera ID when they share
        intrinsics.

    Raises:
        OSError: If the file cannot be opened or read.
        struct.error: If the file contents do not match COLMAP's binary format.
        ValueError: If the file contains an unsupported camera model ID.
    """
    cameras = {}

    with open(path, "rb") as file:
        num_cameras = read_next_bytes(file, 8, "Q")[0]

        for _ in range(num_cameras):
            camera_id, model_id, width, height = read_next_bytes(
                file,
                24,
                "iiQQ",
            )

            try:
                model_name, num_params = COLMAP_CAMERA_MODELS[model_id]
            except KeyError as error:
                raise ValueError(
                    f"Unsupported COLMAP camera model ID: {model_id}"
                ) from error

            params = np.array(
                read_next_bytes(file, 8 * num_params, "d" * num_params),
                dtype=np.float64,
            )
            cameras[camera_id] = {
                "model": model_name,
                "width": width,
                "height": height,
                "params": params,
            }

    return cameras


def camera_params_to_dict(camera: ColmapCameraRecord) -> dict[str, float]:
    """Convert one COLMAP camera's parameter array to named values.

    Args:
        camera: Camera dictionary returned by :func:`read_cameras_binary`.

    Returns:
        A dictionary mapping model-specific names such as ``fx``, ``fy``,
        ``cx``, ``cy``, and distortion coefficients to scalar values. Focal
        lengths and principal-point coordinates are measured in pixels.

    Raises:
        ValueError: If the camera model is unsupported or its parameter count
            is invalid.
    """
    model = camera["model"]
    params = camera["params"]

    try:
        names = COLMAP_CAMERA_PARAM_NAMES[model]
    except KeyError as error:
        raise ValueError(f"Unsupported COLMAP camera model: {model}") from error

    if len(params) != len(names):
        raise ValueError(
            f"Camera model {model} expects {len(names)} parameters, "
            f"but received {len(params)}"
        )

    return {name: float(value) for name, value in zip(names, params, strict=True)}


def get_named_camera_params(
    cameras: dict[int, ColmapCameraRecord],
) -> dict[int, dict[str, float]]:
    """Convert parameter arrays for multiple COLMAP cameras to named values.

    Args:
        cameras: Camera dictionary returned by :func:`read_cameras_binary`.

    Returns:
        A dictionary keyed by camera ID. Each value is a dictionary mapping
        that camera model's parameter names to scalar values. For example, a
        PINHOLE camera maps to ``{"fx": ..., "fy": ..., "cx": ..., "cy":
        ...}``.
    """
    return {
        camera_id: camera_params_to_dict(camera)
        for camera_id, camera in cameras.items()
    }
