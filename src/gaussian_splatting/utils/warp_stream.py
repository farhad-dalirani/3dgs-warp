import torch
import warp as wp


def warp_stream_for_tensor(tensor: torch.Tensor) -> wp.Stream | None:
    """Use the current PyTorch stream for CUDA tensors and None for CPU."""
    if tensor.is_cuda:
        return wp.stream_from_torch(torch.cuda.current_stream(tensor.device))
    return None
