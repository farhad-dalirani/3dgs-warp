from pathlib import Path

import numpy as np

from gaussian_splatting.data.colmap._binary import read_next_bytes
from gaussian_splatting.data.colmap.types import ColmapImageRecord


def read_images_binary(path: str | Path) -> dict[int, ColmapImageRecord]:
    """Read registered images from a COLMAP binary model file.

    COLMAP stores the world-to-camera pose as a Hamilton quaternion ``qvec``
    in ``(qw, qx, qy, qz)`` order and a translation vector ``tvec``.

    Args:
        path: Path to the COLMAP ``images.bin`` file.

    Returns:
        A dictionary keyed by integer image ID. Each value contains:

        - ``qvec``: ``float64`` array of shape ``(4,)`` containing the
          world-to-camera rotation as a Hamilton quaternion in
          ``(qw, qx, qy, qz)`` order.
        - ``tvec``: ``float64`` array of shape ``(3,)`` containing the
          world-to-camera translation. Together, the pose transforms a world
          point with ``x_camera = R(qvec) @ x_world + tvec``.
        - ``camera_id``: ID referencing an entry from ``cameras.bin``.
        - ``name``: Image filename relative to the COLMAP image directory.
        - ``xys``: ``float64`` array of shape ``(N, 2)`` containing observed
          feature coordinates ``(x, y)`` in pixels.
        - ``point3D_ids``: ``int64`` array of shape ``(N,)``. Element ``i``
          gives the ID from ``points3D.bin`` associated with ``xys[i]``;
          ``-1`` means that feature has no reconstructed 3D point.

        The camera center in world coordinates is ``-R(qvec).T @ tvec``.

    Raises:
        OSError: If the file cannot be opened or read.
        EOFError: If an image name is not null-terminated.
        struct.error: If the file contents do not match COLMAP's binary format.
    """
    images = {}

    with open(path, "rb") as file:
        num_images = read_next_bytes(file, 8, "Q")[0]

        for _ in range(num_images):
            values = read_next_bytes(file, 64, "idddddddi")
            image_id = values[0]
            qvec = np.array(values[1:5], dtype=np.float64)
            tvec = np.array(values[5:8], dtype=np.float64)
            camera_id = values[8]

            name_bytes = bytearray()
            while True:
                byte = file.read(1)
                if not byte:
                    raise EOFError("COLMAP image name is not null-terminated")
                if byte == b"\x00":
                    break
                name_bytes.extend(byte)
            name = name_bytes.decode("utf-8")

            num_points2D = read_next_bytes(file, 8, "Q")[0]
            xys = np.empty((num_points2D, 2), dtype=np.float64)
            point3D_ids = np.empty(num_points2D, dtype=np.int64)

            for index in range(num_points2D):
                x, y, point3D_id = read_next_bytes(file, 24, "ddq")
                xys[index] = (x, y)
                point3D_ids[index] = point3D_id

            images[image_id] = {
                "qvec": qvec,
                "tvec": tvec,
                "camera_id": camera_id,
                "name": name,
                "xys": xys,
                "point3D_ids": point3D_ids,
            }

    return images
