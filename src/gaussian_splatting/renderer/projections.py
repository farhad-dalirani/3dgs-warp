import math

import torch
import warp as wp
from torch.autograd.function import once_differentiable

from gaussian_splatting.data.camera import Camera
from gaussian_splatting.model.covariance import build_world_covariance_wp
from gaussian_splatting.utils.warp_stream import warp_stream_for_tensor


def transform_gaussian_covariances_world_to_camera(
    covariances_w: torch.Tensor,
    rotation_wc: torch.Tensor,
) -> torch.Tensor:
    """Rotate world-space Gaussian covariances into camera space.

    Args:
        covariances_w: World-space covariance matrices with shape (N, 3, 3).
        rotation_wc: World-to-camera rotation matrix with shape (3, 3).

    Returns:
        Camera-space covariance matrices with shape (N, 3, 3).

    Raises:
        TypeError: If an input is not a floating-point tensor.
        ValueError: If an input has an unexpected shape or the inputs do not
            share a device and dtype.
    """
    if not torch.is_floating_point(covariances_w) or not torch.is_floating_point(
        rotation_wc
    ):
        raise TypeError("Projection inputs must have a floating-point dtype")
    if covariances_w.ndim != 3 or covariances_w.shape[1:] != (3, 3):
        raise ValueError(
            "Expected covariances_w shape (N, 3, 3), received "
            f"{tuple(covariances_w.shape)}"
        )
    if rotation_wc.shape != (3, 3):
        raise ValueError(
            f"Expected rotation_wc shape (3, 3), received {tuple(rotation_wc.shape)}"
        )
    if (
        rotation_wc.device != covariances_w.device
        or rotation_wc.dtype != covariances_w.dtype
    ):
        raise ValueError("All inputs must use the same device and dtype")

    return rotation_wc @ covariances_w @ rotation_wc.mT


def project_gaussian_covariances_camera_to_pixels(
    covariances_c: torch.Tensor,
    means_c: torch.Tensor,
    focal_lengths_px: torch.Tensor,
    tan_half_fov: torch.Tensor,
    guard_band_factor: float = 1.3,
    minimum_variance_px: float = 0.3,
    *,
    validate_values: bool = True,
    rotation_wc: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project camera-space Gaussian covariances into pixel space.

    This follows the official rasterizer's EWA covariance projection. The
    perspective ratios used by the Jacobian are clamped to a guard band around
    the camera field of view, limiting extreme covariance growth for far
    off-screen Gaussians. An isotropic variance is then added in pixel space to
    ensure a minimum footprint.

    Gaussians must be near-plane culled before calling this function because
    the perspective Jacobian divides by camera-space depth.

    Args:
        validate_values: Check tensor values, requiring CUDA synchronization.
            Set False only for trusted inputs; shape and dtype checks remain.
        covariances_c: Covariance matrices with shape (N, 3, 3). These
            are in world space if rotation_wc is supplied.
        rotation_wc: Optional world-to-camera rotation with shape (3, 3).
        means_c: Camera-space Gaussian centers with shape (N, 3).
        focal_lengths_px: Focal lengths (fx, fy) in pixels with shape
            (2,).
        tan_half_fov: Tangents of the horizontal and vertical half fields of
            view with shape (2,).
        guard_band_factor: Multiplier applied to tan_half_fov. The official
            implementation uses 1.3.
        minimum_variance_px: Isotropic variance added to the two pixel-space
            covariance diagonal entries. The official implementation uses
            0.3.

    Returns:
        Pixel-space covariance matrices with shape (N, 2, 2).

    Raises:
        TypeError: If a tensor input is not floating point.
        ValueError: If an input has an invalid shape, tensor inputs do not
            share a device and dtype, a depth is non-positive, or a scalar
            control is invalid.
    """
    inputs = (covariances_c, means_c, focal_lengths_px, tan_half_fov)
    if any(not torch.is_floating_point(value) for value in inputs):
        raise TypeError("Projection inputs must have a floating-point dtype")
    if covariances_c.ndim != 3 or covariances_c.shape[1:] != (3, 3):
        raise ValueError(
            "Expected covariances_c shape (N, 3, 3), received "
            f"{tuple(covariances_c.shape)}"
        )
    if means_c.ndim != 2 or means_c.shape[1] != 3:
        raise ValueError(
            f"Expected means_c shape (N, 3), received {tuple(means_c.shape)}"
        )
    if covariances_c.shape[0] != means_c.shape[0]:
        raise ValueError(
            "Covariances and means must have the same batch size; received "
            f"{covariances_c.shape[0]} and {means_c.shape[0]}"
        )
    if focal_lengths_px.shape != (2,):
        raise ValueError(
            "Expected focal_lengths_px shape (2,), received "
            f"{tuple(focal_lengths_px.shape)}"
        )
    if tan_half_fov.shape != (2,):
        raise ValueError(
            f"Expected tan_half_fov shape (2,), received {tuple(tan_half_fov.shape)}"
        )
    if any(
        value.device != covariances_c.device or value.dtype != covariances_c.dtype
        for value in (means_c, focal_lengths_px, tan_half_fov)
    ):
        raise ValueError("All inputs must use the same device and dtype")
    if validate_values and not torch.all(means_c[:, 2] > 0):
        raise ValueError("means_c depths must be positive after near-plane culling")
    if not math.isfinite(guard_band_factor) or guard_band_factor <= 0.0:
        raise ValueError("guard_band_factor must be greater than zero")
    if not math.isfinite(minimum_variance_px) or minimum_variance_px < 0.0:
        raise ValueError("minimum_variance_px must be non-negative")

    fx, fy = focal_lengths_px
    tan_fovx, tan_fovy = tan_half_fov

    x = means_c[:, 0]
    y = means_c[:, 1]
    z = means_c[:, 2]

    lim_x = guard_band_factor * tan_fovx
    lim_y = guard_band_factor * tan_fovy

    x_over_z = x / z
    y_over_z = y / z

    x_over_z_clamped = x_over_z.clamp(-lim_x, lim_x)
    y_over_z_clamped = y_over_z.clamp(-lim_y, lim_y)

    # The clamped coordinates are used only for constructing the Jacobian.
    x_for_j = x_over_z_clamped * z
    y_for_j = y_over_z_clamped * z

    J = torch.zeros(
        (means_c.shape[0], 2, 3),
        device=means_c.device,
        dtype=means_c.dtype,
    )

    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -(fx * x_for_j) / (z * z)

    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -(fy * y_for_j) / (z * z)

    if rotation_wc is not None:
        if rotation_wc.shape != (3, 3):
            raise ValueError("Expected rotation_wc shape (3, 3)")
        if rotation_wc.device != J.device or rotation_wc.dtype != J.dtype:
            raise ValueError("All inputs must use the same device and dtype")
        # Compose the rotation with the Jacobian before projecting covariance.
        J = (J.reshape(-1, 3) @ rotation_wc).reshape_as(J)
    covariances_px = J @ covariances_c @ J.mT
    identity_px = torch.eye(2, dtype=means_c.dtype, device=means_c.device)
    covariances_px = covariances_px + minimum_variance_px * identity_px

    return covariances_px


def project_gaussian_covariances_world_to_pixels(
    covariances_w: torch.Tensor,
    means_c: torch.Tensor,
    rotation_wc: torch.Tensor,
    focal_lengths_px: torch.Tensor,
    tan_half_fov: torch.Tensor,
    guard_band_factor: float = 1.3,
    minimum_variance_px: float = 0.3,
) -> torch.Tensor:
    """Transform and project world-space Gaussian covariances into pixels.

    The covariances are first rotated into the camera frame and then mapped
    through the guarded local Jacobian of pinhole projection. Finally, the
    configured minimum isotropic pixel variance is added.

    Args:
        covariances_w: World-space covariance matrices with shape (N, 3, 3).
        means_c: Camera-space Gaussian centers with shape (N, 3). Each
            center determines the projection Jacobian for the corresponding
            covariance.
        rotation_wc: World-to-camera rotation matrix with shape (3, 3).
        focal_lengths_px: Focal lengths (fx, fy) in pixels with shape
            (2,).
        tan_half_fov: Tangents of the horizontal and vertical half fields of
            view with shape (2,).
        guard_band_factor: Field-of-view guard-band multiplier.
        minimum_variance_px: Isotropic variance added in pixel space.

    Returns:
        Pixel-space covariance matrices with shape (N, 2, 2).

    Raises:
        TypeError: If the inputs are not floating-point tensors.
        ValueError: If an input has an unexpected shape, the covariance and
            point batch sizes differ, or the inputs do not share a device and
            dtype.
    """
    covariances_c = transform_gaussian_covariances_world_to_camera(
        covariances_w=covariances_w,
        rotation_wc=rotation_wc,
    )
    return project_gaussian_covariances_camera_to_pixels(
        covariances_c=covariances_c,
        means_c=means_c,
        focal_lengths_px=focal_lengths_px,
        tan_half_fov=tan_half_fov,
        guard_band_factor=guard_band_factor,
        minimum_variance_px=minimum_variance_px,
    )


def transform_gaussian_means_world_to_camera(
    means_w: torch.Tensor,
    camera: Camera,
) -> torch.Tensor:
    """Express world-space Gaussian means in a camera coordinate frame.

    Args:
        means_w: World-space Gaussian centers with shape (N, 3).
        camera: Camera providing the world-to-camera pose.

    Returns:
        Camera-space Gaussian centers means_c with shape (N, 3). The
        final coordinate is signed camera depth.

    Raises:
        ValueError: If means_w has an invalid shape or does not share the
            camera's device and dtype.
    """
    if means_w.ndim != 2 or means_w.shape[1] != 3:
        raise ValueError(
            f"Expected means_w shape (N, 3), received {tuple(means_w.shape)}"
        )

    return camera.transform_world_points_to_camera(points_w=means_w)


def project_gaussian_means_camera_to_pixels(
    means_c: torch.Tensor,
    camera: Camera,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project camera-space Gaussian means into pixel coordinates.

    Args:
        means_c: Camera-space Gaussian centers with shape (N, 3).
        camera: Camera providing the pinhole intrinsics.

    Returns:
        A tuple containing pixel-space Gaussian centers means_px with
        shape (N, 2) and signed camera depths depths_c with shape
        (N,).

    Raises:
        ValueError: If means_c does not have shape (N, 3).
    """
    if means_c.ndim != 2 or means_c.shape[1] != 3:
        raise ValueError(
            f"Expected means_c shape (N, 3), received {tuple(means_c.shape)}"
        )

    return camera.project_camera_points_to_pixels(points_c=means_c)


def project_gaussian_means_world_to_pixels(
    means_w: torch.Tensor,
    camera: Camera,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform and project world-space Gaussian means into one camera.

    Args:
        means_w: World-space Gaussian centers with shape (N, 3).
        camera: Camera providing the world-to-camera pose and pinhole
            intrinsics.

    Returns:
        A tuple containing camera-space centers means_c with shape
        (N, 3), pixel-space centers means_px with shape (N, 2),
        and signed camera depths depths_c with shape (N,).

    Raises:
        ValueError: If means_w has an invalid shape or does not share the
            camera's device and dtype.
    """
    means_c = transform_gaussian_means_world_to_camera(
        means_w=means_w,
        camera=camera,
    )
    means_px, depths_c = project_gaussian_means_camera_to_pixels(
        means_c=means_c,
        camera=camera,
    )
    return means_c, means_px, depths_c


@wp.func
def _world_projection_rows(
    center: wp.vec3,
    rotation: wp.array2d[wp.float32],
    focal: wp.array[wp.float32],
    tan_half_fov: wp.array[wp.float32],
    guard_band: float,
):
    """Compose the perspective Jacobian with the world-to-camera rotation.

    Args:
        center: Camera-space Gaussian center with positive depth.
        rotation: World-to-camera rotation matrix with shape (3, 3).
        focal: Horizontal and vertical focal lengths in pixels.
        tan_half_fov: Tangents of the horizontal and vertical half FOVs.
        guard_band: Multiplier for the normalized coordinate clamp limits.

    Returns:
        Two vec3 values holding the rows of J @ R. The clamp affects the
        Jacobian evaluation while the original center determines depth.
    """
    x, y, z = center[0], center[1], center[2]
    fx = focal[0]
    fy = focal[1]
    lim_x = guard_band * tan_half_fov[0]
    lim_y = guard_band * tan_half_fov[1]
    x_for_j = wp.clamp(x / z, -lim_x, lim_x) * z
    y_for_j = wp.clamp(y / z, -lim_y, lim_y) * z
    row0 = wp.vec3()
    row1 = wp.vec3()
    for axis in range(3):
        row0[axis] = (fx / z) * rotation[0, axis] - (fx * x_for_j / (z * z)) * rotation[
            2, axis
        ]
        row1[axis] = (fy / z) * rotation[1, axis] - (fy * y_for_j / (z * z)) * rotation[
            2, axis
        ]
    return row0, row1


@wp.kernel
def _project_world_covariances_wp(
    covariances: wp.array3d[wp.float32],
    means: wp.array2d[wp.float32],
    rotation: wp.array2d[wp.float32],
    focal: wp.array[wp.float32],
    tan_half_fov: wp.array[wp.float32],
    guard_band: float,
    minimum_variance: float,
    projected: wp.array3d[wp.float32],
):
    """Write one projected covariance per thread.

    For each Gaussian, compose the guard-band-clamped perspective Jacobian
    J with the world-to-camera rotation R to form A = J @ R. Write
    A @ covariance @ A.T and add the minimum variance to both diagonal entries.

    Args:
        covariances: World-space covariance matrices of shape (N, 3, 3).
        means: Corresponding camera-space centers of shape (N, 3).
        rotation: World-to-camera rotation of shape (3, 3).
        focal: Horizontal and vertical focal lengths in pixels, shape (2,).
        tan_half_fov: Tangents of the horizontal and vertical half fields
            of view, shape (2,).
        guard_band: Positive multiplier for the half-field-of-view tangents.
        minimum_variance: Nonnegative variance added to both diagonal entries.
        projected: Writable output of shape (N, 2, 2), in pixel units squared.
    """
    index = wp.tid()
    row0, row1 = _world_projection_rows(
        wp.vec3(means[index, 0], means[index, 1], means[index, 2]),
        rotation,
        focal,
        tan_half_fov,
        guard_band,
    )

    row0_cov = wp.vec3()
    row1_cov = wp.vec3()
    for axis in range(3):
        column = wp.vec3(
            covariances[index, 0, axis],
            covariances[index, 1, axis],
            covariances[index, 2, axis],
        )
        row0_cov[axis] = wp.dot(row0, column)
        row1_cov[axis] = wp.dot(row1, column)
    projected[index, 0, 0] = wp.dot(row0_cov, row0) + minimum_variance
    projected[index, 0, 1] = wp.dot(row0_cov, row1)
    projected[index, 1, 0] = wp.dot(row1_cov, row0)
    projected[index, 1, 1] = wp.dot(row1_cov, row1) + minimum_variance


def project_cached_covariances_cuda(
    covariances: torch.Tensor,
    means: torch.Tensor,
    rotation: torch.Tensor,
    focal: torch.Tensor,
    tan_half_fov: torch.Tensor,
    guard_band: float,
    minimum_variance: float,
) -> torch.Tensor:
    """Project precomputed world-space covariances with a forward-only launch.

    All inputs must be float32 tensors on the same CUDA device. The caller
    must cull Gaussians behind the near plane and keep the covariance and
    center rows aligned. This function launches a forward-only Warp kernel
    on PyTorch's current CUDA stream.

    Args:
        covariances: World-space covariance matrices of shape (N, 3, 3).
        means: Camera-space centers of shape (N, 3) with positive depth.
        rotation: World-to-camera rotation of shape (3, 3).
        focal: Horizontal and vertical focal lengths in pixels, shape (2,).
        tan_half_fov: Tangents of the horizontal and vertical half fields
            of view, shape (2,).
        guard_band: Positive multiplier for the limits used when clamping
            normalized center coordinates in the perspective Jacobian.
        minimum_variance: Nonnegative variance in pixels squared added to
            both output diagonal entries.

    Returns:
        Float32 pixel-space covariance matrices of shape (N, 2, 2), in the
        same Gaussian order and on the same CUDA device as the inputs.
    """
    projected = means.new_empty((means.shape[0], 2, 2))
    _launch_world_covariance_projection(
        (covariances, means, rotation, focal, tan_half_fov),
        projected,
        guard_band,
        minimum_variance,
    )
    return projected


def _launch_world_covariance_projection(
    inputs: tuple[torch.Tensor, ...],
    projected: torch.Tensor,
    guard_band: float,
    minimum_variance: float,
    gradients: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Launch the forward projection or its adjoint on the current stream.

    Args:
        inputs: Aligned float32 CUDA tensors in kernel argument order.
            World covariances have shape (N, 3, 3), camera-space means have
            shape (N, 3), rotation has shape (3, 3), and focal lengths and
            half-field-of-view tangents each have shape (2,).
        projected: Pixel-space covariance buffer with shape (N, 2, 2).
            Forward fills it and the adjoint receives the saved forward buffer.
        guard_band: Positive multiplier used to clamp the perspective Jacobian.
        minimum_variance: Nonnegative pixel variance added to both diagonals.
        gradients: Optional tuple of zeroed world covariance and camera-space
            mean gradient buffers, followed by the upstream pixel-space
            covariance gradient. Each buffer matches its primal tensor.
    """
    if projected.shape[0] == 0:
        return
    wp.init()
    adj_inputs = []
    adj_outputs = []
    if gradients is not None:
        grad_covariance, grad_means, grad_projected = gradients
        adj_inputs = [
            wp.from_torch(grad_covariance, requires_grad=False),
            wp.from_torch(grad_means, requires_grad=False),
            None,
            None,
            None,
            None,
            None,
        ]
        adj_outputs = [wp.from_torch(grad_projected, requires_grad=False)]
    wp.launch(
        _project_world_covariances_wp,
        dim=projected.shape[0],
        inputs=[
            *(wp.from_torch(tensor, requires_grad=False) for tensor in inputs),
            guard_band,
            minimum_variance,
        ],
        outputs=[wp.from_torch(projected, requires_grad=False)],
        adj_inputs=adj_inputs,
        adj_outputs=adj_outputs,
        device=wp.device_from_torch(projected.device),
        stream=warp_stream_for_tensor(projected),
        adjoint=gradients is not None,
        record_tape=False,
    )


class ProjectWorldCovariances(torch.autograd.Function):
    """Fused CUDA projection with first-order gradients for scene parameters.

    The camera rotation and intrinsics are fixed. The autograd bridge returns
    gradients for the world covariances and camera-space Gaussian means.
    """

    @staticmethod
    def forward(
        ctx,
        covariances: torch.Tensor,
        means: torch.Tensor,
        rotation: torch.Tensor,
        focal: torch.Tensor,
        tan_half_fov: torch.Tensor,
        guard_band: float,
        minimum_variance: float,
    ) -> torch.Tensor:
        """Project world-space covariance and save the operands for backward.

        Args:
            ctx: PyTorch autograd context for saving tensors and scalar settings.
            covariances: Float32 world-space covariances of shape (N, 3, 3).
            means: Aligned camera-space centers with shape (N, 3) and positive
                depth after near-plane culling.
            rotation: Fixed world-to-camera rotation of shape (3, 3).
            focal: Fixed focal lengths in pixels, shape (2,).
            tan_half_fov: Fixed tangents of the half fields of view, shape (2,).
            guard_band: Positive multiplier for the Jacobian clamping limits.
            minimum_variance: Nonnegative pixel variance added to both diagonals.

        Returns:
            Float32 pixel-space covariances of shape (N, 2, 2), in the same
            row order and on the same CUDA device as the inputs.
        """
        inputs = (covariances, means, rotation, focal, tan_half_fov)
        projected = project_cached_covariances_cuda(
            *inputs, guard_band, minimum_variance
        )
        ctx.save_for_backward(*inputs, projected)
        ctx.guard_band = guard_band
        ctx.minimum_variance = minimum_variance
        return projected

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_projected: torch.Tensor):
        """Run Warp's adjoint for the covariance and center inputs.

        Args:
            ctx: PyTorch autograd context with saved forward tensors and settings.
            grad_projected: Upstream pixel-space covariance gradients of
                shape (N, 2, 2).

        Returns:
            World covariance gradients of shape (N, 3, 3), camera-space mean
            gradients of shape (N, 3), and None for each fixed camera or
            scalar input, in forward argument order.
        """
        *inputs, projected = ctx.saved_tensors
        covariances, means, *_ = inputs
        grad_covariance = torch.zeros_like(covariances)
        grad_means = torch.zeros_like(means)
        _launch_world_covariance_projection(
            tuple(inputs),
            projected,
            ctx.guard_band,
            ctx.minimum_variance,
            (grad_covariance, grad_means, grad_projected.contiguous()),
        )
        return grad_covariance, grad_means, None, None, None, None, None


@wp.kernel
def _project_selected_gaussians_wp(
    logs: wp.array(dtype=wp.vec3),
    quats: wp.array(dtype=wp.vec4),
    indices: wp.array(dtype=wp.int64),
    means: wp.array(dtype=wp.vec3),
    rotation: wp.array2d[wp.float32],
    focal: wp.array[wp.float32],
    principal: wp.array[wp.float32],
    tan_half_fov: wp.array[wp.float32],
    guard_band: float,
    minimum_variance: float,
    projected: wp.array3d[wp.float32],
    pixels: wp.array(dtype=wp.vec2),
    depths: wp.array(dtype=wp.float32),
):
    """Project one selected Gaussian per thread using its original model row.

    Args:
        logs: Three axis log scales per model row.
        quats: Nonzero (w, x, y, z) quaternion per model row.
        indices: Int64 model row IDs, one per selected Gaussian.
        means: One camera-space center per model row. Selected depths are positive.
        rotation: World-to-camera rotation matrix with shape (3, 3).
        focal: Horizontal and vertical focal lengths in pixels.
        principal: Principal point in pixel units.
        tan_half_fov: Tangents of the horizontal and vertical half FOVs.
        guard_band: Multiplier for the Jacobian clamp limits.
        minimum_variance: Pixel variance added to each output diagonal entry.
        projected: Writable (M, 2, 2) output for the M selected Gaussians.
        pixels: Writable (M,) array of vec2 pixel centers.
        depths: Writable (M,) array of depths used for sorting.

    Each thread reads the center, scales, and quaternion using the same
    model row ID and writes all three outputs in selection order. The
    intermediate 3x3 world covariance stays in thread-local storage.
    The guard band limits the covariance Jacobian evaluation. Pixel
    centers use the unclamped pinhole projection.
    """
    index = wp.tid()
    row = indices[index]
    covariance = build_world_covariance_wp(logs[row], quats[row])
    center = means[row]
    z = center[2]
    pixels[index] = wp.vec2(
        (center[0] / z) * focal[0] + principal[0],
        (center[1] / z) * focal[1] + principal[1],
    )
    depths[index] = z
    row0, row1 = _world_projection_rows(
        center, rotation, focal, tan_half_fov, guard_band
    )

    row0_cov = wp.vec3()
    row1_cov = wp.vec3()
    for axis in range(3):
        column = wp.vec3(
            covariance[0, axis],
            covariance[1, axis],
            covariance[2, axis],
        )
        row0_cov[axis] = wp.dot(row0, column)
        row1_cov[axis] = wp.dot(row1, column)
    projected[index, 0, 0] = wp.dot(row0_cov, row0) + minimum_variance
    projected[index, 0, 1] = wp.dot(row0_cov, row1)
    projected[index, 1, 0] = wp.dot(row1_cov, row0)
    projected[index, 1, 1] = wp.dot(row1_cov, row1) + minimum_variance


def _launch_selected_gaussian_projection(
    arrays: tuple[torch.Tensor, ...],
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    settings: tuple[float, float],
    gradients: tuple[torch.Tensor, ...] | None = None,
) -> None:
    """Launch the fused CUDA kernel or its adjoint on the current PyTorch stream.

    Args:
        arrays: Contiguous CUDA tensors in kernel order: log scales,
            quaternions, selected int64 row IDs, camera-space centers,
            rotation, focal lengths, principal point, and half-FOV tangents.
        outputs: Contiguous float32 buffers for M selected rows. Pixel
            covariances have shape (M, 2, 2), pixel centers (M, 2), and camera
            depths (M,). Forward writes all three. Backward uses the saved
            buffers and receives upstream gradients for covariances and centers.
        settings: Guard-band multiplier followed by minimum pixel variance.
        gradients: Supply zero-initialized destination buffers for log scales,
            quaternions, and centers, followed by the upstream gradients
            for pixel covariances and centers. Omit to launch forward.
    """
    covariance, pixels, depths = outputs
    if covariance.shape[0] == 0:
        return
    wp.init()
    dtypes = (wp.vec3, wp.vec4, None, wp.vec3, None, None, None, None)
    inputs = [
        wp.from_torch(t, dtype=d, requires_grad=False)
        for t, d in zip(arrays, dtypes, strict=True)
    ]
    adj_in, adj_out = [], []
    if gradients is not None:
        log_grad, quat_grad, means_grad, grad_covariance, grad_pixels = gradients
        adj_in = [
            wp.from_torch(log_grad, dtype=wp.vec3, requires_grad=False),
            wp.from_torch(quat_grad, dtype=wp.vec4, requires_grad=False),
            None,
            wp.from_torch(means_grad, dtype=wp.vec3, requires_grad=False),
            None,
            None,
            None,
            None,
            None,
            None,
        ]
        adj_out = [
            wp.from_torch(grad_covariance, requires_grad=False),
            wp.from_torch(grad_pixels, dtype=wp.vec2, requires_grad=False),
            None,
        ]
    wp.launch(
        _project_selected_gaussians_wp,
        dim=covariance.shape[0],
        inputs=[*inputs, *settings],
        outputs=[
            wp.from_torch(tensor, dtype=dtype, requires_grad=False)
            for tensor, dtype in zip(outputs, (None, wp.vec2, None), strict=True)
        ],
        adj_inputs=adj_in,
        adj_outputs=adj_out,
        adjoint=gradients is not None,
        device=wp.device_from_torch(covariance.device),
        stream=warp_stream_for_tensor(covariance),
        record_tape=False,
    )


class ProjectSelectedGaussians(torch.autograd.Function):
    """Project selected CUDA Gaussians directly from the full model arrays.

    The kernel reads camera-space centers by model ID and emits the compact
    covariances and pixel centers used by rasterization. Its adjoint
    accumulates both outputs' contributions into full-model center gradients.
    """

    @staticmethod
    def forward(
        ctx,
        logs: torch.Tensor,
        quats: torch.Tensor,
        indices: torch.Tensor,
        means: torch.Tensor,
        rotation: torch.Tensor,
        focal: torch.Tensor,
        principal: torch.Tensor,
        tan_half_fov: torch.Tensor,
        guard_band: float,
        minimum_variance: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build and project covariances and project centers for selected CUDA rows.

        Args:
            ctx: Autograd context that saves the inputs and outputs for backward.
            logs: Axis log scales with shape (N, 3) for all model rows.
            quats: Nonzero (w, x, y, z) quaternions with shape (N, 4).
            indices: Int64 IDs of the M Gaussians past the near plane.
            means: Full camera-space center tensor with shape (N, 3).
            rotation: Fixed world-to-camera rotation with shape (3, 3).
            focal: Fixed horizontal and vertical focal lengths in pixels.
            principal: Fixed principal point in pixels.
            tan_half_fov: Fixed tangents of the horizontal and vertical half FOVs.
            guard_band: Multiplier for the Jacobian clamp limits.
            minimum_variance: Pixel variance added to each output diagonal entry.

        Returns:
            Pixel covariances (M, 2, 2), centers (M, 2), and depths (M,)
            in the order of indices. Pixel centers and covariances support
            first-order gradients. Depths are non-differentiable because
            the renderer uses them for discrete tile sorting.
        """
        arrays = tuple(
            t.contiguous()
            for t in (
                logs,
                quats,
                indices,
                means,
                rotation,
                focal,
                principal,
                tan_half_fov,
            )
        )
        count = indices.numel()
        outputs = (
            means.new_empty((count, 2, 2)),
            means.new_empty((count, 2)),
            means.new_empty(count),
        )
        ctx.mark_non_differentiable(outputs[2])
        ctx.save_for_backward(*arrays, *outputs)
        ctx.settings = guard_band, minimum_variance
        _launch_selected_gaussian_projection(arrays, outputs, ctx.settings)
        return outputs

    @staticmethod
    @once_differentiable
    def backward(
        ctx, grad_covariance: torch.Tensor, grad_pixels: torch.Tensor, _grad_depths
    ):
        """Differentiate the fused operation with Warp's adjoint.

        Args:
            ctx: Autograd context with the saved tensors and projection settings.
            grad_covariance: Pixel covariance gradient with shape (M, 2, 2).
            grad_pixels: Pixel center gradient with shape (M, 2).
            _grad_depths: Ignored gradient for the discrete sorting input.

        Returns:
            Gradients in forward input order. Log-scale and quaternion gradients
            have one row per model Gaussian, with zeros for unselected rows.
            Center gradients have shape (N, 3) in full model row order
            and include contributions from projected covariances and pixel
            centers. Unselected center rows also receive zero gradients.
            Indices and fixed camera settings have None entries.
        """
        *arrays, covariance, pixels, depths = ctx.saved_tensors
        gradients = tuple(torch.zeros_like(arrays[i]) for i in (0, 1, 3))
        _launch_selected_gaussian_projection(
            tuple(arrays),
            (covariance, pixels, depths),
            ctx.settings,
            (*gradients, grad_covariance.contiguous(), grad_pixels.contiguous()),
        )
        grad_logs, grad_quats, grad_means = gradients
        return (
            grad_logs,
            grad_quats,
            None,
            grad_means,
            None,
            None,
            None,
            None,
            None,
            None,
        )
