import torch


def quaternion_to_rotation_matrix(
    qvec: torch.Tensor, *, validate_values: bool = True
) -> torch.Tensor:
    """Convert Hamilton quaternions to rotation matrices.

    Args:
        validate_values: Check tensor values, requiring CUDA synchronization.
            Set False only for trusted inputs; shape and dtype checks remain.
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
    if validate_values and torch.any(norms == 0):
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


def compute_camera_to_pixel_jacobian(
    points_c: torch.Tensor,
    focal_length: torch.Tensor,
) -> torch.Tensor:
    """Return the Jacobian of pixel coordinates with respect to camera points.

    This linearizes pinhole projection around a camera-space point ``P0`` as
    ``pixel(P) ≈ pixel(P0) + J(P0) @ (P - P0)``.

    Args:
        points_c: Camera-space Cartesian coordinates ``(x, y, z)`` with shape
            ``(N, 3)``.
        focal_length: Focal lengths ``(fx, fy)`` in pixels, with shape ``(2,)``.

    Returns:
        Projection Jacobians with shape ``(N, 2, 3)``. The last two dimensions
        contain the derivatives of ``(u, v)`` with respect to ``(x, y, z)``.

    Raises:
        ValueError: If ``points_c`` does not have shape ``(N, 3)`` or
            ``focal_length`` does not have shape ``(2,)``.
    """
    if points_c.ndim != 2 or points_c.shape[1] != 3:
        raise ValueError(
            f"Expected points_c shape (N, 3), received {tuple(points_c.shape)}"
        )
    if focal_length.shape != (2,):
        raise ValueError(
            f"Expected focal_length shape (2,), received {tuple(focal_length.shape)}"
        )

    fx, fy = focal_length.unbind(dim=-1)

    # Split camera-space coordinates into one value per point.
    x, y, z = points_c.unbind(dim=-1)

    inv_z = 1.0 / z
    inv_z2 = inv_z.square()

    zeros = torch.zeros_like(z)

    # du/d(x, y, z) = (fx/z, 0, -fx*x/z^2)
    row_u = torch.stack(
        (
            inv_z * fx,
            zeros,
            -x * fx * inv_z2,
        ),
        dim=-1,
    )

    # dv/d(x, y, z) = (0, fy/z, -fy*y/z^2)
    row_v = torch.stack(
        (
            zeros,
            fy * inv_z,
            -fy * y * inv_z2,
        ),
        dim=-1,
    )

    # Stack the u and v derivative rows into one 2x3 Jacobian per point.
    return torch.stack((row_u, row_v), dim=-2)


def transform_world_points_to_camera(
    points_w: torch.Tensor,
    rotation: torch.Tensor,
    translation: torch.Tensor,
) -> torch.Tensor:
    """Express world-space points in a camera's coordinate frame.

    Applies the world-to-camera rigid transform ``p_camera = R p_world + t``.
    With points stored as rows, this is evaluated as ``points @ R.T + t``.
    No perspective projection is performed.

    Args:
        points_w: World-space Cartesian coordinates with shape ``(N, 3)``.
        rotation: Rotation from world axes to camera axes, with shape
            ``(3, 3)``.
        translation: Camera-space translation applied after rotation, with
            shape ``(3,)``.

    Returns:
        Cartesian coordinates in camera space with shape ``(N, 3)``. The
        third component is each point's signed depth along the camera's
        viewing axis.

    Raises:
        ValueError: If an input has an unexpected shape, or if ``points_w`` and
            ``rotation`` have different devices or dtypes.
    """
    if points_w.ndim != 2 or points_w.shape[1] != 3:
        raise ValueError(
            f"Expected points_w shape (N, 3), received {tuple(points_w.shape)}"
        )
    if rotation.shape != (3, 3):
        raise ValueError(
            f"Expected rotation shape (3, 3), received {tuple(rotation.shape)}"
        )
    if translation.shape != (3,):
        raise ValueError(
            f"Expected translation shape (3,), received {tuple(translation.shape)}"
        )
    if points_w.device != rotation.device:
        raise ValueError(
            "Points and camera must be on the same device; "
            f"received {points_w.device} and {rotation.device}"
        )
    if points_w.dtype != rotation.dtype:
        raise ValueError(
            "Points and camera must have the same dtype; "
            f"received {points_w.dtype} and {rotation.dtype}"
        )

    return points_w @ rotation.mT + translation


def project_camera_points_to_pixels(
    points_c: torch.Tensor,
    focal_length: torch.Tensor,
    principal_point: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project camera-space points onto the image plane.

    Uses the pinhole equations ``u = fx * x / z + cx`` and
    ``v = fy * y / z + cy``. Lens distortion and image-bound clipping are not
    applied.

    Args:
        points_c: Camera-space Cartesian coordinates ``(x, y, z)`` with shape
            ``(N, 3)``.
        focal_length: Focal lengths ``(fx, fy)`` in pixels, with shape ``(2,)``.
        principal_point: Principal point ``(cx, cy)`` in pixels, with shape
            ``(2,)``.

    Returns:
        A tuple of pixel coordinates ``(u, v)`` with shape ``(N, 2)`` and
        signed camera-space depths ``z`` with shape ``(N,)``. Points behind
        the camera have negative depth; points at zero depth produce non-finite
        pixel coordinates.

    Raises:
        ValueError: If ``points_c`` does not have shape ``(N, 3)``, or if an
            intrinsic parameter does not have shape ``(2,)``.
    """
    if points_c.ndim != 2 or points_c.shape[1] != 3:
        raise ValueError(
            f"Expected points_c shape (N, 3), received {tuple(points_c.shape)}"
        )
    if focal_length.shape != (2,):
        raise ValueError(
            f"Expected focal_length shape (2,), received {tuple(focal_length.shape)}"
        )
    if principal_point.shape != (2,):
        raise ValueError(
            "Expected principal_point shape (2,), received "
            f"{tuple(principal_point.shape)}"
        )

    depths = points_c[:, 2]
    normalized = points_c[:, :2] / depths[:, None]
    pixels = normalized * focal_length + principal_point
    return pixels, depths


def project_world_points_to_pixels(
    points_w: torch.Tensor,
    rotation: torch.Tensor,
    translation: torch.Tensor,
    focal_length: torch.Tensor,
    principal_point: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project world-space 3D points into image pixels with a pinhole camera.

    Args:
        points_w: World-space points with shape ``(N, 3)``.
        rotation: World-to-camera rotation matrix with shape ``(3, 3)``.
        translation: World-to-camera translation with shape ``(3,)``.
        focal_length: Horizontal and vertical focal lengths with shape ``(2,)``.
        principal_point: Principal-point coordinates with shape ``(2,)``.

    Returns:
        A tuple containing pixel coordinates with shape ``(N, 2)`` and
        camera-space depths with shape ``(N,)``. Points behind the camera have
        non-positive depth. Distortion is not applied.

    Raises:
        ValueError: If any input has an unexpected shape, or if ``points_w`` and
            ``rotation`` have different devices or dtypes.
    """
    points_c = transform_world_points_to_camera(
        points_w,
        rotation,
        translation,
    )
    return project_camera_points_to_pixels(
        points_c,
        focal_length,
        principal_point,
    )
