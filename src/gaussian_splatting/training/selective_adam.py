"""Update the Adam state for Gaussian rows with tile coverage."""

import math

import torch
import warp as wp

from gaussian_splatting.utils.warp_stream import warp_stream_for_tensor


@wp.kernel
def _update_visible_rows(
    ids: wp.array(dtype=wp.int64),
    parameter: wp.array(dtype=wp.float32),
    gradient: wp.array(dtype=wp.float32),
    first: wp.array(dtype=wp.float32),
    second: wp.array(dtype=wp.float32),
    row_width: int,
    beta1: float,
    beta2: float,
    step_size: float,
    correction2: float,
    epsilon: float,
):
    """Update parameters and Adam moments in place for the selected rows.

    Each thread updates one scalar in a selected row. The launch size is
    the number of selected rows multiplied by their scalar width.

    Args:
        ids: Unique Gaussian row indices into the model buffers.
        parameter: Flattened parameter buffer.
        gradient: Flattened gradient buffer in the same row order.
        first: Flattened first-moment buffer.
        second: Flattened second-moment buffer.
        row_width: Number of parameter scalars per Gaussian.
        beta1: First-moment decay.
        beta2: Second-moment decay.
        step_size: Learning rate divided by the first-moment bias correction.
        correction2: Square root of the second-moment bias correction.
        epsilon: Numerical stabilizer added to the denominator.
    """
    index = wp.tid()
    offset = ids[index // row_width] * wp.int64(row_width) + wp.int64(index % row_width)
    grad = gradient[offset]
    moment = beta1 * first[offset] + (1.0 - beta1) * grad
    variance = beta2 * second[offset] + (1.0 - beta2) * grad * grad
    first[offset] = moment
    second[offset] = variance
    parameter[offset] -= (
        step_size * moment / (wp.sqrt(variance) / correction2 + epsilon)
    )


class SelectiveAdam(torch.optim.Adam):
    """Adam with dense moment storage and updates restricted to visible rows.

    The state uses the standard Adam keys so that density control can remap
    moments and reset opacity without special handling. Each parameter keeps
    the usual step counter for bias correction, while invisible rows keep
    their values and moments for the next view that sees them.
    """

    @classmethod
    def from_adam(cls, optimizer: torch.optim.Adam) -> "SelectiveAdam":
        """Take over the same parameters and moments from a training Adam instance.

        The caller must retire the source optimizer after the transfer. Moment
        tensors are reused in place. Only the scalar step counters are copied
        to the CPU, where Selective Adam computes bias correction.

        Args:
            optimizer: Training Adam instance whose parameter groups and
                initialized state are transferred.

        Returns:
            Selective optimizer bound to the same parameters and moment tensors,
            with independent copies of the current step counters.
        """
        selective = cls([dict(group, fused=None) for group in optimizer.param_groups])
        for parameter, state in optimizer.state.items():
            if state:
                selective.state[parameter] = dict(
                    state, step=state["step"].to(device="cpu", copy=True)
                )
        return selective

    @torch.no_grad()
    def step(self, closure=None, *, visible_ids: torch.Tensor):
        """Apply Adam to unique model row IDs from the current render.

        Invisible rows keep their parameter values and both moments. The step
        counter advances for each nonempty parameter with a gradient, even if
        the view has no contributing rows. CUDA float32 parameters use a Warp
        kernel on the current Torch stream. Other devices and floating dtypes
        use the equivalent Torch update.

        Args:
            closure: Optional callable that reevaluates the model with gradients
                enabled and returns the loss.
            visible_ids: One-dimensional tensor of unique, in-range int64 model
                row indices on the same device as the parameters.

        Returns:
            The loss returned by the closure, or None if no closure was supplied.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None or parameter.numel() == 0:
                    continue
                state = self.state[parameter]
                if not state:
                    state["step"] = torch.zeros((), device="cpu")
                    state["exp_avg"] = torch.zeros_like(parameter)
                    state["exp_avg_sq"] = torch.zeros_like(parameter)
                state["step"].add_(1)
                if visible_ids.numel() == 0:
                    continue
                step = state["step"].item()
                first, second = state["exp_avg"], state["exp_avg_sq"]
                step_size = group["lr"] / (1.0 - beta1**step)
                correction2 = math.sqrt(1.0 - beta2**step)
                epsilon = group["eps"]
                if parameter.is_cuda and parameter.dtype == torch.float32:
                    row_width = parameter.numel() // parameter.shape[0]
                    tensors = (parameter, gradient.contiguous(), first, second)
                    wp.launch(
                        _update_visible_rows,
                        dim=visible_ids.numel() * row_width,
                        inputs=[
                            wp.from_torch(visible_ids, requires_grad=False),
                            *(
                                wp.from_torch(t.view(-1), requires_grad=False)
                                for t in tensors
                            ),
                            row_width,
                            beta1,
                            beta2,
                            step_size,
                            correction2,
                            epsilon,
                        ],
                        device=wp.device_from_torch(parameter.device),
                        stream=warp_stream_for_tensor(parameter),
                        record_tape=False,
                    )
                    torch.autograd.graph.increment_version(parameter)
                else:
                    grad = gradient[visible_ids]
                    moment = first[visible_ids].lerp(grad, 1.0 - beta1)
                    variance = (
                        second[visible_ids]
                        .mul(beta2)
                        .addcmul(grad, grad, value=1.0 - beta2)
                    )
                    first[visible_ids] = moment
                    second[visible_ids] = variance
                    parameter[visible_ids] = parameter[visible_ids].addcdiv(
                        moment,
                        variance.sqrt().div_(correction2).add_(epsilon),
                        value=-step_size,
                    )
        return loss
