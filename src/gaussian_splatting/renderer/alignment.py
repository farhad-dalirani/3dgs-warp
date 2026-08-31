import torch


def select_aligned(
    mask: torch.Tensor,
    *tensors: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Select matching rows from tensors aligned along their first dimension."""
    return tuple(tensor[mask] for tensor in tensors)


def select_aligned_list(
    mask: torch.Tensor,
    values: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Select entries from a list aligned with a one-dimensional mask."""
    selected = []
    for value, keep in zip(values, mask, strict=True):
        if keep.item():
            selected.append(value)
    return selected
