import torch
from torch import nn

from gaussian_splatting.model import GaussianSplattingModel


@torch.no_grad()
def replace_gaussian_rows(
    model: GaussianSplattingModel,
    optimizer: torch.optim.Adam,
    retained_ids: torch.Tensor,
    children: dict[str, torch.Tensor],
) -> None:
    """Keep selected rows and append children with zero Adam moments.

    Update the model and optimizer in place. Initialized Adam state keeps
    the group step counter and the moment rows for surviving Gaussians.

    Args:
        model: Model whose per-Gaussian parameters are bound to Adam.
        optimizer: Adam configured with one named parameter per group.
        retained_ids: Original row indices to keep, in output order.
        children: New rows keyed by parameter name, aligned across groups.
    """
    for group in optimizer.param_groups:
        name = group["name"]
        old_parameter = group["params"][0]
        new_rows = children[name]
        parameter = nn.Parameter(
            torch.cat((old_parameter[retained_ids], new_rows)),
            requires_grad=old_parameter.requires_grad,
        )
        old_state = optimizer.state.get(old_parameter)
        if old_state:
            state = old_state.copy()
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in state:
                    moment = state[key]
                    new_moments = moment.new_zeros(new_rows.shape)
                    state[key] = torch.cat((moment[retained_ids], new_moments))
            optimizer.state[parameter] = state
            del optimizer.state[old_parameter]
        group["params"][0] = parameter
        setattr(model, name, parameter)


@torch.no_grad()
def reset_opacity(model: GaussianSplattingModel, optimizer: torch.optim.Adam) -> None:
    """Cap each Gaussian's opacity at 0.01 and clear opacity Adam moments.

    Update the opacity logits in place and preserve Adam's step counter.

    Args:
        model: Model whose opacity logits are updated.
        optimizer: Adam optimizer that owns the model's opacity parameter.
    """
    logits = model.opacity_logits
    logits.clamp_(max=logits.new_tensor(0.01).logit())
    state = optimizer.state.get(logits, {})
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        if key in state:
            state[key].zero_()
