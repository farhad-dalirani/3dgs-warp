import numpy as np


def quaternion_to_rotation_matrix(qvec: np.ndarray) -> np.ndarray:
    """Convert a Hamilton quaternion to a 3x3 rotation matrix.

    This NumPy helper is intended for dataset and visualization geometry. Model
    code that requires batching, GPU execution, or gradients should use a
    PyTorch implementation instead.

    Args:
        qvec: Quaternion in ``(qw, qx, qy, qz)`` order.

    Returns:
        A ``float64`` rotation matrix of shape ``(3, 3)``.

    Raises:
        ValueError: If the quaternion does not contain four values or has zero
            norm.
    """
    qvec = np.asarray(qvec, dtype=np.float64)
    if qvec.shape != (4,):
        raise ValueError(f"Expected quaternion shape (4,), received {qvec.shape}")

    norm = np.linalg.norm(qvec)
    if norm == 0:
        raise ValueError("A zero quaternion does not define a rotation")

    qw, qx, qy, qz = qvec / norm
    return np.array(
        [
            [
                1 - 2 * (qy**2 + qz**2),
                2 * (qx * qy - qw * qz),
                2 * (qx * qz + qw * qy),
            ],
            [
                2 * (qx * qy + qw * qz),
                1 - 2 * (qx**2 + qz**2),
                2 * (qy * qz - qw * qx),
            ],
            [
                2 * (qx * qz - qw * qy),
                2 * (qy * qz + qw * qx),
                1 - 2 * (qx**2 + qy**2),
            ],
        ],
        dtype=np.float64,
    )
