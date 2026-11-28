import torch
import warp as wp
from torch.autograd.function import FunctionCtx, once_differentiable

from gaussian_splatting.utils.warp_stream import warp_stream_for_tensor

_SH_DC = wp.constant(0.28209479177387814)
MAX_SH_DEGREE = 3


@wp.func
def _evaluate_sh_bands(
    color: wp.vec3,
    coefficients: wp.array2d(dtype=wp.vec3),
    row: int,
    offset: int,
    view_direction: wp.vec3,
    degree: int,
) -> wp.vec3:
    """Add directional SH bands and the RGB offset to the DC contribution.

    Args:
        color: RGB contribution from the degree-zero coefficient.
        coefficients: RGB coefficient vectors indexed by Gaussian and band.
        row: Gaussian row in the coefficient array.
        offset: Zero when the table includes DC, or -1 when it starts at
            the first directional coefficient.
        view_direction: World-space vector from camera to Gaussian.
        degree: Highest active SH degree, from 0 through 3.

    Returns:
        RGB with the 0.5 offset applied, before clamping.
    """
    if degree >= 1:
        direction = wp.normalize(view_direction)
        x, y, z = direction[0], direction[1], direction[2]
        color += 0.4886025119029199 * (
            -y * coefficients[row, 1 + offset]
            + z * coefficients[row, 2 + offset]
            - x * coefficients[row, 3 + offset]
        )

        if degree >= 2:
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z
            color += 1.0925484305920792 * (
                xy * coefficients[row, 4 + offset]
                - yz * coefficients[row, 5 + offset]
                - xz * coefficients[row, 7 + offset]
            )
            color += (
                0.31539156525252005
                * (2.0 * zz - xx - yy)
                * coefficients[row, 6 + offset]
            )
            color += 0.5462742152960396 * (xx - yy) * coefficients[row, 8 + offset]

            if degree >= 3:
                color -= 0.5900435899266435 * (
                    y * (3.0 * xx - yy) * coefficients[row, 9 + offset]
                    + x * (xx - 3.0 * yy) * coefficients[row, 15 + offset]
                )
                color += 2.890611442640554 * xy * z * coefficients[row, 10 + offset]
                color -= (
                    0.4570457994644658
                    * (4.0 * zz - xx - yy)
                    * (
                        y * coefficients[row, 11 + offset]
                        + x * coefficients[row, 13 + offset]
                    )
                )
                color += (
                    0.3731763325901154
                    * z
                    * (2.0 * zz - 3.0 * (xx + yy))
                    * coefficients[row, 12 + offset]
                )
                color += (
                    1.445305721320277 * z * (xx - yy) * coefficients[row, 14 + offset]
                )

    return color + wp.vec3(0.5)


@wp.kernel
def _evaluate_sh(
    coefficients: wp.array2d(dtype=wp.vec3),
    view_directions: wp.array(dtype=wp.vec3),
    degree: int,
    colors: wp.array(dtype=wp.vec3),
) -> None:
    """Evaluate the real SH basis through the active degree.

    Each thread handles one Gaussian. For degrees above zero, it normalizes
    the viewing direction and sums the RGB coefficients weighted by the SH
    basis values. Degree zero reads only the DC coefficient and needs no
    direction. Warp generates the adjoint for this kernel.

    Args:
        coefficients: Array of shape (N, K) containing RGB coefficient vectors
            in Graphdeco order.
        view_directions: One world-space camera-to-Gaussian vector per row.
        degree: Highest SH degree to include, from 0 through 3.
        colors: Output array with one RGB vector per Gaussian, including the
            0.5 offset. The caller clamps negative channels.
    """
    i = wp.tid()
    color = _SH_DC * coefficients[i, 0]
    colors[i] = _evaluate_sh_bands(
        color, coefficients, i, 0, view_directions[i], degree
    )


@wp.kernel
def _evaluate_indexed_sh(
    dc: wp.array2d(dtype=wp.vec3),
    higher: wp.array2d(dtype=wp.vec3),
    gaussian_indices: wp.array(dtype=wp.int64),
    view_directions: wp.array(dtype=wp.vec3),
    degree: int,
    colors: wp.array(dtype=wp.vec3),
):
    """Read model coefficients by Gaussian ID and write RGB per selected row.

    Args:
        dc: One RGB coefficient vector per model row.
        higher: Directional RGB coefficients in SH order after DC.
        gaussian_indices: In-range int64 model row ID for each output row.
        view_directions: World-space camera-to-Gaussian vectors aligned with IDs.
        degree: Highest SH degree to evaluate.
        colors: Writable buffer with one unclamped RGB vector per selected row.
    """
    i = wp.tid()
    row = int(gaussian_indices[i])
    colors[i] = _evaluate_sh_bands(
        _SH_DC * dc[row, 0], higher, row, -1, view_directions[i], degree
    )


def sh_coefficient_count(degree: int) -> int:
    """Count all SH coefficients from degree zero through the given degree.

    Args:
        degree: Highest included degree, from 0 through 3.

    Returns:
        (degree + 1) ** 2 coefficients per color channel.

    Raises:
        TypeError: If degree is not an integer.
        ValueError: If degree is outside the supported range.
    """
    if not isinstance(degree, int) or isinstance(degree, bool):
        raise TypeError("SH degree must be an integer")
    if not 0 <= degree <= MAX_SH_DEGREE:
        raise ValueError(f"SH degree must be between 0 and {MAX_SH_DEGREE}")
    return (degree + 1) ** 2


def _as_warp_vector_array(tensor: torch.Tensor) -> wp.array:
    """View PyTorch storage as a Warp array of three-component vectors.

    Args:
        tensor: Contiguous float32 tensor whose final dimension is RGB or XYZ.

    Returns:
        A Warp array sharing the tensor's storage on the same device. The
        trailing dimension becomes one Warp vector and the other dimensions
        remain array dimensions. Adjoint buffers are supplied at launch.
    """
    return wp.from_torch(tensor, dtype=wp.vec3, requires_grad=False)


def _launch_sh(
    coefficients: torch.Tensor,
    view_directions: torch.Tensor,
    degree: int,
    colors: torch.Tensor,
    gradients: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Launch SH evaluation or its generated adjoint in place.

    All tensors must be contiguous float32 on the same CPU or CUDA device.
    The launch uses one thread per Gaussian. On CUDA it uses PyTorch's
    current stream on that device, so surrounding tensor operations are
    ordered with the kernel. PyTorch manages backward dispatch and no Warp
    tape is recorded.

    Args:
        coefficients: SH coefficients of shape (N, K, 3), where K covers all
            bands through degree.
        view_directions: World-space camera-to-Gaussian vectors of shape
            (N, 3). The kernel normalizes them when degree is above zero.
        degree: Highest active SH degree, from 0 through 3.
        colors: Buffer of shape (N, 3). Forward fills it with unclamped RGB.
            Backward supplies the saved forward buffer to the adjoint.
        gradients: When supplied, run the adjoint with a tuple of coefficient
            gradient buffer, direction gradient buffer, and upstream RGB
            gradients. Each tensor matches the shape of its corresponding
            forward tensor. Zero the first two buffers before a fresh
            backward pass because the adjoint accumulates into them.
    """
    wp.init()
    device = wp.device_from_torch(coefficients.device)
    stream = warp_stream_for_tensor(coefficients)
    adj_inputs = []
    adj_outputs = []
    if gradients is not None:
        grad_coefficients, grad_directions, grad_colors = gradients
        adj_inputs = [
            _as_warp_vector_array(grad_coefficients),
            _as_warp_vector_array(grad_directions),
            None,
        ]
        adj_outputs = [_as_warp_vector_array(grad_colors)]

    wp.launch(
        _evaluate_sh,
        dim=len(coefficients),
        inputs=[
            _as_warp_vector_array(coefficients),
            _as_warp_vector_array(view_directions),
            degree,
        ],
        outputs=[_as_warp_vector_array(colors)],
        adj_inputs=adj_inputs,
        adj_outputs=adj_outputs,
        device=device,
        stream=stream,
        adjoint=gradients is not None,
        record_tape=False,
    )


class _EvaluateSH(torch.autograd.Function):
    """Expose Warp evaluation and its first-order adjoint to PyTorch."""

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        coefficients: torch.Tensor,
        view_directions: torch.Tensor,
        degree: int,
    ) -> torch.Tensor:
        """Prepare contiguous inputs and save the forward launch operands.

        Args:
            ctx: PyTorch autograd context.
            coefficients: SH coefficients of shape (N, K, 3).
            view_directions: Camera-to-Gaussian vectors of shape (N, 3).
            degree: Highest active SH degree.

        Returns:
            RGB of shape (N, 3) before negative channels are clamped.
        """
        coefficients = coefficients.contiguous()
        view_directions = view_directions.contiguous()
        colors = coefficients.new_empty((len(coefficients), 3))
        if len(coefficients):
            _launch_sh(coefficients, view_directions, degree, colors)
        ctx.save_for_backward(coefficients, view_directions, colors)
        ctx.degree = degree
        return colors

    @staticmethod
    @once_differentiable
    def backward(
        ctx: FunctionCtx, grad_colors: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Run Warp's generated adjoint with the upstream color gradient.

        Args:
            ctx: PyTorch autograd context holding the forward tensors and degree.
            grad_colors: Upstream RGB gradients of shape (N, 3). When called
                through evaluate_sh_colors, these include the clamp gradient.

        Returns:
            A tuple with coefficient gradients of shape (N, K, 3), direction
            gradients of shape (N, 3), and None for the integer degree.
            Inactive coefficients receive zero gradient.
        """
        coefficients, view_directions, colors = ctx.saved_tensors
        grad_coefficients = torch.zeros_like(coefficients)
        grad_directions = torch.zeros_like(view_directions)
        if len(coefficients):
            _launch_sh(
                coefficients,
                view_directions,
                ctx.degree,
                colors,
                (grad_coefficients, grad_directions, grad_colors.contiguous()),
            )
        return grad_coefficients, grad_directions, None


def _launch_indexed_sh(
    inputs: tuple[torch.Tensor, ...],
    colors: torch.Tensor,
    degree: int,
    gradients: tuple[torch.Tensor, ...] | None = None,
) -> None:
    """Launch indexed SH evaluation or its adjoint on PyTorch's CUDA stream.

    Args:
        inputs: Contiguous CUDA tensors in kernel order: DC coefficients,
            directional coefficients, Gaussian IDs, and view directions.
        colors: Float32 (M, 3) buffer that forward writes and backward reuses.
        degree: Highest active SH degree.
        gradients: In backward, the zeroed DC, directional, and view-direction
            gradient buffers, followed by the upstream RGB gradient.
    """
    if colors.shape[0] == 0:
        return
    dc, higher, indices, directions = inputs
    wp.init()
    adj_inputs, adj_outputs = [], []
    if gradients is not None:
        grad_dc, grad_higher, grad_directions, upstream = gradients
        adj_inputs = [
            _as_warp_vector_array(grad_dc),
            _as_warp_vector_array(grad_higher),
            None,
            _as_warp_vector_array(grad_directions),
            None,
        ]
        adj_outputs = [_as_warp_vector_array(upstream)]
    wp.launch(
        _evaluate_indexed_sh,
        dim=colors.shape[0],
        inputs=[
            _as_warp_vector_array(dc),
            _as_warp_vector_array(higher),
            wp.from_torch(indices, requires_grad=False),
            _as_warp_vector_array(directions),
            degree,
        ],
        outputs=[_as_warp_vector_array(colors)],
        adj_inputs=adj_inputs,
        adj_outputs=adj_outputs,
        device=wp.device_from_torch(colors.device),
        stream=warp_stream_for_tensor(colors),
        adjoint=gradients is not None,
        record_tape=False,
    )


class _EvaluateIndexedSH(torch.autograd.Function):
    """Read coefficients by model row and differentiate into the full arrays."""

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        dc: torch.Tensor,
        higher: torch.Tensor,
        indices: torch.Tensor,
        directions: torch.Tensor,
        degree: int,
    ) -> torch.Tensor:
        """Evaluate selected colors and save the inputs for backward.

        Args:
            ctx: PyTorch autograd context that saves the contiguous inputs,
                the output buffer, and the active degree.
            dc: Float32 DC coefficients with shape (N, 1, 3).
            higher: Float32 directional coefficients with shape (N, K, 3).
            indices: Int64 model IDs for the M selected Gaussians.
            directions: Float32 camera-to-Gaussian vectors with shape (M, 3),
                aligned with indices.
            degree: Highest active SH degree.

        Returns:
            Unclamped float32 RGB with shape (M, 3) in selection order.
        """
        inputs = tuple(t.contiguous() for t in (dc, higher, indices, directions))
        colors = directions.new_empty((directions.shape[0], 3))
        _launch_indexed_sh(inputs, colors, degree)
        ctx.save_for_backward(*inputs, colors)
        ctx.degree = degree
        return colors

    @staticmethod
    @once_differentiable
    def backward(ctx: FunctionCtx, upstream: torch.Tensor):
        """Accumulate first-order gradients through the indexed SH reads.

        Args:
            ctx: Autograd context holding the forward tensors and SH degree.
            upstream: RGB gradient with shape (M, 3).

        Returns:
            Gradients in forward input order. Coefficient gradients have one
            row per model Gaussian, and repeated IDs accumulate into the same
            row. Unselected rows and inactive bands receive zeros. Direction
            gradients follow selection order. IDs and degree receive None.
        """
        *inputs, colors = ctx.saved_tensors
        dc, higher, _, directions = inputs
        gradients = tuple(torch.zeros_like(t) for t in (dc, higher, directions))
        _launch_indexed_sh(
            tuple(inputs), colors, ctx.degree, (*gradients, upstream.contiguous())
        )
        grad_dc, grad_higher, grad_directions = gradients
        return grad_dc, grad_higher, None, grad_directions, None


def evaluate_indexed_sh_colors(
    dc: torch.Tensor,
    higher: torch.Tensor,
    indices: torch.Tensor,
    directions: torch.Tensor,
    degree: int,
) -> torch.Tensor:
    """Evaluate float32 CUDA colors for trusted, in-range model row IDs.

    Args:
        dc: Float32 DC coefficients with shape (N, 1, 3).
        higher: Float32 directional coefficients with shape (N, K, 3),
            with enough bands for degree.
        indices: Int64 model row IDs of shape (M,), each in [0, N).
        directions: Float32 world-space camera-to-Gaussian vectors with
            shape (M, 3), aligned with indices.
        degree: Highest active SH degree, from 0 through 3.

    Returns:
        Float32 CUDA RGB with shape (M, 3) in the order of indices.
        Negative channels are clamped to zero.

    All inputs share one CUDA device. Unselected coefficient rows receive
    zero gradient, and repeated row IDs accumulate into the same row.
    """
    return _EvaluateIndexedSH.apply(dc, higher, indices, directions, degree).clamp_min(
        0.0
    )


def rgb_to_sh_dc(rgb: torch.Tensor) -> torch.Tensor:
    """Encode RGB as degree-zero SH coefficients.

    Args:
        rgb: Floating-point tensor with a final dimension of three channels.

    Returns:
        A tensor of the same shape, with 0.5 subtracted and each channel
        divided by the constant degree-zero basis value.
    """
    return (rgb - 0.5) / _SH_DC


def sh_dc_to_rgb(dc: torch.Tensor) -> torch.Tensor:
    """Decode the direction-independent RGB contribution.

    Args:
        dc: Degree-zero coefficients with a final dimension of three channels.

    Returns:
        RGB of the same shape. Each channel is scaled by the degree-zero
        basis value, shifted by 0.5, and clamped to a minimum of zero.
    """
    return (dc * _SH_DC + 0.5).clamp_min(0.0)


def initialize_sh_coefficients(
    rgb: torch.Tensor, max_degree: int = MAX_SH_DEGREE
) -> torch.Tensor:
    """Initialize SH coefficients from normalized point-cloud RGB.

    Args:
        rgb: Floating-point RGB tensor of shape (N, 3) with values in [0, 1].
        max_degree: Highest degree to allocate, from 0 through 3.

    Returns:
        Tensor of shape (N, (max_degree + 1) ** 2, 3) with the input dtype and
        device. Index zero encodes the input RGB. All higher coefficients
        start at zero, so initial color is independent of view direction.

    Raises:
        TypeError: If RGB is not floating point or the degree is not an integer.
        ValueError: If the shape, RGB values, or degree are out of range.
    """
    count = sh_coefficient_count(max_degree)
    if not torch.is_floating_point(rgb):
        raise TypeError("RGB must have a floating-point dtype")
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError("RGB must have shape (N, 3)")
    if not ((rgb >= 0.0) & (rgb <= 1.0)).all():
        raise ValueError("RGB values must be finite and in the range [0, 1]")
    dc = rgb_to_sh_dc(rgb).unsqueeze(1)
    return torch.cat((dc, rgb.new_zeros((len(rgb), count - 1, 3))), dim=1)


def evaluate_sh_colors(
    coefficients: torch.Tensor,
    view_directions_w: torch.Tensor,
    degree: int,
) -> torch.Tensor:
    """Evaluate RGB through the requested degree using NVIDIA Warp.

    The active degree selects a prefix of the allocated coefficients. Degree
    zero evaluates the DC band alone and is independent of viewing direction.
    PyTorch autograd applies the clamp gradient and dispatches to Warp's
    generated adjoint for first-order coefficient and direction gradients.

    Args:
        coefficients: Float32 tensor of shape (N, K, 3), in Graphdeco
            coefficient order, with at least (degree + 1) ** 2 coefficients.
        view_directions_w: Finite float32 vectors of shape (N, 3), pointing
            from the camera center to each Gaussian in world space. Warp
            normalizes the directions. Both tensors use the same CPU or CUDA
            device.
        degree: Highest active degree, from 0 through 3.

    Returns:
        Float32 RGB tensor of shape (N, 3) on the input device. The 0.5
        offset is added before clamping negative channels to zero. Values
        above one are preserved.

    Raises:
        TypeError: If the degree is not an integer or tensors are not float32.
        ValueError: If the degree, shapes, or devices are incompatible.
    """
    count = sh_coefficient_count(degree)
    if coefficients.ndim != 3 or coefficients.shape[1] < count:
        raise ValueError(f"Coefficients must have shape (N, K, 3) with K >= {count}")
    if coefficients.shape[2] != 3:
        raise ValueError("Coefficients must have three RGB channels")
    if view_directions_w.shape != (len(coefficients), 3):
        raise ValueError("View directions must have shape (N, 3)")
    if coefficients.dtype != torch.float32 or view_directions_w.dtype != torch.float32:
        raise TypeError("Coefficients and view directions must use float32")
    if (
        coefficients.device != view_directions_w.device
        or coefficients.device.type not in {"cpu", "cuda"}
    ):
        raise ValueError(
            "Coefficients and view directions must share a CPU or CUDA device"
        )
    return _EvaluateSH.apply(coefficients, view_directions_w, degree).clamp_min(0.0)
