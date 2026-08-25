from pathlib import Path

import numpy as np

from gaussian_splatting.data.colmap._binary import read_next_bytes


def read_points3D_binary(path: str | Path) -> dict:
    """Read 3D points from a COLMAP binary model file.

    Args:
        path: Path to the COLMAP ``points3D.bin`` file.

    Returns:
        A dictionary mapping each 3D point ID to a dictionary containing its
        ``xyz`` coordinates, ``rgb`` color, reprojection ``error``, observed
        ``image_ids``, and corresponding ``point2D_idxs``.

    Raises:
        OSError: If the file cannot be opened or read.
        struct.error: If the file contents do not match COLMAP's binary format.
    """
    points3D = {}

    with open(path, "rb") as file:
        num_points = read_next_bytes(file, 8, "Q")[0]

        for _ in range(num_points):
            values = read_next_bytes(file, 43, "QdddBBBd")

            point3D_id = values[0]
            xyz = np.array(values[1:4], dtype=np.float64)
            rgb = np.array(values[4:7], dtype=np.uint8)
            error = values[7]

            track_length = read_next_bytes(file, 8, "Q")[0]
            image_ids = np.empty(track_length, dtype=np.int32)
            point2D_idxs = np.empty(track_length, dtype=np.int32)

            for i in range(track_length):
                image_id, point2D_idx = read_next_bytes(file, 8, "ii")
                image_ids[i] = image_id
                point2D_idxs[i] = point2D_idx

            points3D[point3D_id] = {
                "xyz": xyz,
                "rgb": rgb,
                "error": error,
                "image_ids": image_ids,
                "point2D_idxs": point2D_idxs,
            }

    return points3D
