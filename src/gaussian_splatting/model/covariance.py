import torch
import warp as wp
from torch.autograd.function import once_differentiable

from gaussian_splatting.utils.geometry import quaternion_to_rotation_matrix
from gaussian_splatting.utils.warp_stream import warp_stream_for_tensor


def _validate_covariance_inputs(scales: torch.Tensor, qvec: torch.Tensor) -> None:
    """Validate the tensor metadata required for covariance construction.

    Args:
        scales: Axis scales or log scales with shape (..., 3).
        qvec: Quaternions with shape (..., 4) in (w, x, y, z) order.

    Raises:
        TypeError: Either tensor has a non-floating dtype.
        ValueError: The shapes, batch dimensions, devices, or dtypes are
            incompatible.
    """
    if not torch.is_floating_point(scales):
        raise TypeError("Scales must have a floating-point dtype")
    if scales.ndim == 0 or scales.shape[-1] != 3:
        raise ValueError(
            f"Expected scales shape (..., 3), received {tuple(scales.shape)}"
        )

    if not torch.is_floating_point(qvec):
        raise TypeError("Quaternions must have a floating-point dtype")
    if qvec.ndim == 0 or qvec.shape[-1] != 4:
        raise ValueError(
            f"Expected quaternion shape (..., 4), received {tuple(qvec.shape)}"
        )

    if scales.shape[:-1] != qvec.shape[:-1]:
        raise ValueError(
            "Scales and quaternions must have matching batch dimensions; "
            f"received {tuple(scales.shape)} and {tuple(qvec.shape)}"
        )

    if scales.device != qvec.device or scales.dtype != qvec.dtype:
        raise ValueError("Scales and quaternions must use the same device and dtype")


def build_covariance(
    scales: torch.Tensor,
    qvec: torch.Tensor,
    *,
    validate_values: bool = True,
) -> torch.Tensor:
    """Build 3D covariance matrices from scales and quaternions.

    Args:
        validate_values: Check tensor values, requiring CUDA synchronization.
            Set False only for trusted inputs; shape and dtype checks remain.
        scales: Axis scales with shape (..., 3).
        qvec: Quaternions with shape (..., 4) in
            (qw, qx, qy, qz) order.

    Returns:
        Covariance matrices with shape (..., 3, 3).
    """
    _validate_covariance_inputs(scales, qvec)
    rotation = quaternion_to_rotation_matrix(qvec, validate_values=validate_values)

    # L = R @ diag(scales), implemented by scaling columns of R.
    transform = rotation * scales.unsqueeze(-2)

    # Covariance = L L.T = R diag(scales ^ 2) R.T
    return transform @ transform.mT


@wp.func
def build_world_covariance_wp(logs: wp.vec3, q: wp.vec4) -> wp.mat33:
    """Build a Gaussian's world-space covariance in thread-local storage.

    Args:
        logs: Logarithmic standard deviations along the three local axes.
        q: Nonzero quaternion in (w, x, y, z) order, normalized here.

    Returns:
        The symmetric 3x3 covariance R @ diag(exp(2 * logs)) @ R.T,
        where R is the rotation represented by the normalized quaternion.
    """
    q = q / wp.length(q)
    w, x, y, z = q[0], q[1], q[2], q[3]
    rotation = wp.mat33(
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        1.0 - 2.0 * (x * x + y * y),
    )
    scales = wp.vec3(wp.exp(logs[0]), wp.exp(logs[1]), wp.exp(logs[2]))
    transform = rotation * wp.diag(scales)
    return transform * wp.transpose(transform)


@wp.kernel
def _build_covariance_wp(
    log_scales: wp.array(dtype=wp.vec3),
    quaternions: wp.array(dtype=wp.vec4),
    gaussian_indices: wp.array(dtype=wp.int64),
    covariances: wp.array(dtype=wp.mat33),
):
    """Build one Gaussian's world-space covariance per thread.

    Each thread exponentiates the axis log scales, normalizes the
    quaternion to form a rotation R, and computes L @ L.T, where
    L = R @ diag(scales).

    Args:
        log_scales: One vector of three axis log scales per Gaussian.
        quaternions: One nonzero quaternion per Gaussian in (w, x, y, z) order.
        gaussian_indices: Input row IDs for compact output. An empty array
            selects identity row mapping for the dense launch.
        covariances: Output array with one 3x3 matrix per selected row.
    """
    row = wp.tid()
    gaussian_id = row
    if gaussian_indices.shape[0] != 0:
        gaussian_id = int(gaussian_indices[row])
    covariances[row] = build_world_covariance_wp(
        log_scales[gaussian_id], quaternions[gaussian_id]
    )


def _launch_covariance(
    log_scales: torch.Tensor,
    qvec: torch.Tensor,
    covariance: torch.Tensor,
    gaussian_indices: torch.Tensor,
    gradients: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Launch covariance construction or accumulate its adjoint on PyTorch's stream.

    Args:
        log_scales: Contiguous float32 CUDA tensor of shape (N, 3).
        qvec: Contiguous float32 CUDA tensor of shape (N, 4) in (w, x, y, z) order.
        covariance: Contiguous float32 CUDA tensor of shape (M, 3, 3).
            The forward kernel writes it and the adjoint uses the saved tensor.
        gaussian_indices: Contiguous int64 source rows of shape (M,), or
            an empty tensor for a dense launch with M = N.
        gradients: When provided, launch the adjoint. Supply the zero-initialized
            destination buffers for log-scale and quaternion gradients, followed
            by the upstream covariance gradient. Each buffer matches the shape,
            dtype, and device of its corresponding tensor.
    """
    if covariance.shape[0] == 0:
        return

    wp.init()
    adj_inputs = []
    adj_outputs = []
    if gradients is not None:
        grad_scales, grad_qvec, grad_covariance = gradients
        adj_inputs = [
            wp.from_torch(grad_scales, dtype=wp.vec3, requires_grad=False),
            wp.from_torch(grad_qvec, dtype=wp.vec4, requires_grad=False),
            None,
        ]
        adj_outputs = [
            wp.from_torch(grad_covariance, dtype=wp.mat33, requires_grad=False)
        ]

    wp.launch(
        _build_covariance_wp,
        dim=covariance.shape[0],
        inputs=[
            wp.from_torch(log_scales, dtype=wp.vec3, requires_grad=False),
            wp.from_torch(qvec, dtype=wp.vec4, requires_grad=False),
            wp.from_torch(gaussian_indices, requires_grad=False),
        ],
        outputs=[wp.from_torch(covariance, dtype=wp.mat33, requires_grad=False)],
        adj_inputs=adj_inputs,
        adj_outputs=adj_outputs,
        adjoint=gradients is not None,
        device=wp.device_from_torch(log_scales.device),
        stream=warp_stream_for_tensor(log_scales),
        record_tape=False,
    )


class _BuildCovariance(torch.autograd.Function):
    """Expose the fused CUDA covariance kernel and its first derivatives."""

    @staticmethod
    def forward(
        ctx,
        log_scales: torch.Tensor,
        qvec: torch.Tensor,
        gaussian_indices: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute world-space covariances from float32 CUDA parameters.

        Args:
            ctx: Autograd context that saves the contiguous inputs and output
                for the backward launch.
            log_scales: Axis log scales with shape (N, 3).
            qvec: Nonzero quaternions with shape (N, 4) in (w, x, y, z) order.
            gaussian_indices: Optional int64 source rows of shape (M,).
                Dense construction uses all N rows.

        Returns:
            World-space covariance matrices with shape (M, 3, 3), where
            M equals N for dense construction.
        """
        log_scales = log_scales.contiguous()
        qvec = qvec.contiguous()
        count = log_scales.shape[0]
        if gaussian_indices is None:
            gaussian_indices = log_scales.new_empty(0, dtype=torch.int64)
        else:
            gaussian_indices = gaussian_indices.contiguous()
            count = gaussian_indices.numel()
        covariance = log_scales.new_empty((count, 3, 3))
        _launch_covariance(log_scales, qvec, covariance, gaussian_indices)
        ctx.save_for_backward(log_scales, qvec, covariance, gaussian_indices)
        return covariance

    @staticmethod
    @once_differentiable
    def backward(
        ctx, grad_covariance: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Compute first-order gradients with respect to both input tensors.

        Args:
            ctx: Autograd context holding the saved forward tensors.
            grad_covariance: Upstream world-space covariance gradient of
                shape (M, 3, 3).

        Returns:
            Gradients for the log scales and quaternions, with shapes (N, 3)
            and (N, 4), respectively, followed by None for the indices.
            Rows absent from the selection receive zero gradients.
        """
        log_scales, qvec, covariance, gaussian_indices = ctx.saved_tensors
        grad_scales = torch.zeros_like(log_scales)
        grad_qvec = torch.zeros_like(qvec)
        _launch_covariance(
            log_scales,
            qvec,
            covariance,
            gaussian_indices,
            (grad_scales, grad_qvec, grad_covariance.contiguous()),
        )
        return grad_scales, grad_qvec, None


def build_covariance_from_parameters(
    log_scales: torch.Tensor,
    qvec: torch.Tensor,
    *,
    validate_values: bool = True,
    gaussian_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build covariance from unconstrained logarithmic scale parameters.

    Gaussian scales are optimized in log space so they can take any real
    value while their activated geometric scales remain strictly positive.
    For trusted float32 CUDA batches that require gradients, Warp fuses
    scale activation, quaternion normalization, and covariance construction
    and computes their first derivatives in a single backward kernel.

    Args:
        validate_values: Check tensor values, requiring CUDA synchronization.
            Set False only for trusted inputs; shape and dtype checks remain.
        log_scales: Unconstrained logarithmic axis scales with shape
            (..., 3).
        qvec: Quaternions with shape (..., 4) in
            (qw, qx, qy, qz) order.

        gaussian_indices: Optional one-dimensional int64 row IDs for a
            two-dimensional parameter batch. Trusted CUDA callers provide
            in-range IDs on the parameter device.

    Returns:
        Covariance matrices with shape (..., 3, 3), or (M, 3, 3) for M
        selected rows in their supplied order.
    """
    if gaussian_indices is not None and (
        log_scales.ndim != 2
        or gaussian_indices.ndim != 1
        or gaussian_indices.dtype != torch.int64
        or gaussian_indices.device != log_scales.device
    ):
        raise ValueError("Expected int64 row IDs on the device of a parameter batch")

    if (
        not validate_values
        and log_scales.is_cuda
        and log_scales.dtype == torch.float32
        and log_scales.ndim == 2
        and torch.is_grad_enabled()
        and (log_scales.requires_grad or qvec.requires_grad)
    ):
        _validate_covariance_inputs(log_scales, qvec)
        return _BuildCovariance.apply(log_scales, qvec, gaussian_indices)

    scales = torch.exp(log_scales)
    covariance = build_covariance(
        scales=scales, qvec=qvec, validate_values=validate_values
    )
    return covariance if gaussian_indices is None else covariance[gaussian_indices]
