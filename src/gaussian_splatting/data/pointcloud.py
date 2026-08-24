import struct

import numpy as np


def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
    data = fid.read(num_bytes)
    return struct.unpack(endian_character + format_char_sequence, data)


def read_points3D_binary(path):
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

    with open(path, "rb") as fid:
        num_points = read_next_bytes(fid, 8, "Q")[0]

        for _ in range(num_points):
            # point3D_id: uint64
            # xyz: 3 x double
            # rgb: 3 x uint8
            # error: double
            binary_format = "QdddBBBd"
            byte_count = 8 + 8 * 3 + 3 + 8

            values = read_next_bytes(
                fid,
                byte_count,
                binary_format
            )

            point3D_id = values[0]
            xyz = np.array(values[1:4], dtype=np.float64)
            rgb = np.array(values[4:7], dtype=np.uint8)
            error = values[7]

            # Number of observations in the track
            track_length = read_next_bytes(fid, 8, "Q")[0]

            image_ids = np.empty(track_length, dtype=np.int32)
            point2D_idxs = np.empty(track_length, dtype=np.int32)

            for i in range(track_length):
                image_id, point2D_idx = read_next_bytes(
                    fid,
                    8,
                    "ii"
                )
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



