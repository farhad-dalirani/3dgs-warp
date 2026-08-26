import struct
from pathlib import Path

import numpy as np
import pytest

from gaussian_splatting.data.colmap import (
    camera_params_to_dict,
    read_cameras_binary,
    read_images_binary,
    read_points3D_binary,
)


def write_binary(path: Path, *chunks: bytes) -> Path:
    path.write_bytes(b"".join(chunks))
    return path


def test_read_cameras_binary_supports_shared_pinhole_models(tmp_path: Path) -> None:
    path = write_binary(
        tmp_path / "cameras.bin",
        struct.pack("<Q", 2),
        struct.pack("<iiQQ", 4, 0, 640, 480),
        struct.pack("<ddd", 500.0, 320.0, 240.0),
        struct.pack("<iiQQ", 9, 1, 1920, 1080),
        struct.pack("<dddd", 1000.0, 1001.0, 960.0, 540.0),
    )

    cameras = read_cameras_binary(path)

    assert set(cameras) == {4, 9}
    assert cameras[4]["model"] == "SIMPLE_PINHOLE"
    assert cameras[4]["width"] == 640
    assert cameras[4]["height"] == 480
    np.testing.assert_array_equal(cameras[4]["params"], [500.0, 320.0, 240.0])
    assert camera_params_to_dict(cameras[9]) == {
        "fx": 1000.0,
        "fy": 1001.0,
        "cx": 960.0,
        "cy": 540.0,
    }


def test_read_cameras_binary_rejects_unknown_model(tmp_path: Path) -> None:
    path = write_binary(
        tmp_path / "cameras.bin",
        struct.pack("<Q", 1),
        struct.pack("<iiQQ", 1, 99, 640, 480),
    )

    with pytest.raises(ValueError, match="Unsupported COLMAP camera model ID: 99"):
        read_cameras_binary(path)


def test_read_images_binary_reads_pose_features_and_point_links(
    tmp_path: Path,
) -> None:
    path = write_binary(
        tmp_path / "images.bin",
        struct.pack("<Q", 1),
        struct.pack(
            "<idddddddi",
            7,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            2.0,
            3.0,
            4,
        ),
        b"nested/frame.jpg\x00",
        struct.pack("<Q", 2),
        struct.pack("<ddq", 12.5, 20.25, 101),
        struct.pack("<ddq", 30.0, 40.0, -1),
    )

    images = read_images_binary(path)
    image = images[7]

    assert image["camera_id"] == 4
    assert image["name"] == "nested/frame.jpg"
    np.testing.assert_array_equal(image["qvec"], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(image["tvec"], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(image["xys"], [[12.5, 20.25], [30.0, 40.0]])
    np.testing.assert_array_equal(image["point3D_ids"], [101, -1])


def test_read_images_binary_rejects_unterminated_name(tmp_path: Path) -> None:
    path = write_binary(
        tmp_path / "images.bin",
        struct.pack("<Q", 1),
        struct.pack("<idddddddi", 1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1),
        b"frame.jpg",
    )

    with pytest.raises(EOFError, match="not null-terminated"):
        read_images_binary(path)


def test_read_points3d_binary_reads_color_error_and_track(tmp_path: Path) -> None:
    path = write_binary(
        tmp_path / "points3D.bin",
        struct.pack("<Q", 1),
        struct.pack("<QdddBBBd", 101, 1.5, -2.0, 3.25, 10, 20, 30, 0.125),
        struct.pack("<Q", 2),
        struct.pack("<ii", 7, 0),
        struct.pack("<ii", 8, 12),
    )

    points = read_points3D_binary(path)
    point = points[101]

    np.testing.assert_array_equal(point["xyz"], [1.5, -2.0, 3.25])
    np.testing.assert_array_equal(point["rgb"], [10, 20, 30])
    assert point["rgb"].dtype == np.uint8
    assert point["error"] == 0.125
    np.testing.assert_array_equal(point["image_ids"], [7, 8])
    np.testing.assert_array_equal(point["point2D_idxs"], [0, 12])


@pytest.mark.parametrize(
    ("filename", "contents", "reader"),
    [
        ("cameras.bin", struct.pack("<Q", 1) + b"short", read_cameras_binary),
        ("images.bin", struct.pack("<Q", 1) + b"short", read_images_binary),
        ("points3D.bin", struct.pack("<Q", 1) + b"short", read_points3D_binary),
    ],
)
def test_binary_readers_reject_truncated_records(
    tmp_path: Path,
    filename: str,
    contents: bytes,
    reader: object,
) -> None:
    path = write_binary(tmp_path / filename, contents)

    with pytest.raises(struct.error):
        reader(path)  # type: ignore[operator]
