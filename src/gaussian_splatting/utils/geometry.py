import torch


def quaternion_to_rotation_matrix(qvec: torch.Tensor) -> torch.Tensor:
    """Convert Hamilton quaternions to rotation matrices.

    Args:
        qvec: Floating-point tensor with shape ``(..., 4)`` containing
            quaternions in ``(qw, qx, qy, qz)`` order. Quaternions are
            normalized internally.

    Returns:
        Rotation matrices with shape ``(..., 3, 3)`` on the same device and
        with the same dtype as ``qvec``. A single input of shape ``(4,)``
        returns a matrix of shape ``(3, 3)``.

    Raises:
        TypeError: If ``qvec`` is not a floating-point tensor.
        ValueError: If the final dimension is not four or any quaternion has
            zero norm.
    """
    if not torch.is_floating_point(qvec):
        raise TypeError("Quaternion tensor must have a floating-point dtype")
    if qvec.ndim == 0 or qvec.shape[-1] != 4:
        raise ValueError(
            f"Expected quaternion shape (..., 4), received {tuple(qvec.shape)}"
        )

    norms = torch.linalg.vector_norm(qvec, dim=-1, keepdim=True)
    if torch.any(norms == 0):
        raise ValueError("A zero quaternion does not define a rotation")

    qw, qx, qy, qz = (qvec / norms).unbind(dim=-1)
    entries = torch.stack(
        (
            1 - 2 * (qy.square() + qz.square()),
            2 * (qx * qy - qw * qz),
            2 * (qx * qz + qw * qy),
            2 * (qx * qy + qw * qz),
            1 - 2 * (qx.square() + qz.square()),
            2 * (qy * qz - qw * qx),
            2 * (qx * qz - qw * qy),
            2 * (qy * qz + qw * qx),
            1 - 2 * (qx.square() + qy.square()),
        ),
        dim=-1,
    )
    return entries.reshape(qvec.shape[:-1] + (3, 3))
