import faiss
import torch
from faiss.contrib import torch_utils as _faiss_torch_utils  # noqa: F401


def _exclude_self_and_select_neighbors(
    squared_distances: torch.Tensor,
    indices: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """Remove each query point's exact index and retain its nearest matches."""
    query_indices = torch.arange(
        indices.shape[0],
        device=indices.device,
    ).unsqueeze(1)
    without_self = squared_distances.masked_fill(indices == query_indices, torch.inf)
    return without_self.topk(k, dim=1, largest=False, sorted=True).values


def nearest_neighbor_distances(
    points: torch.Tensor,
    k: int = 3,
) -> torch.Tensor:
    """Find Euclidean distances to each point's nearest neighbors with FAISS.

    Args:
        points: Contiguous or non-contiguous CPU or CUDA ``float32`` tensor
            with shape ``(N, 3)`` containing 3D point positions. The tensor is
            detached because FAISS neighbor search is not differentiable.
        k: Number of neighbors to return for each point. Must satisfy
            ``1 <= k < N``.

    Returns:
        ``float32`` tensor on the same device as ``points`` with shape
        ``(N, k)``. Each row contains ascending Euclidean distances to
        neighbors other than the query point itself. Distinct points at
        identical positions may have zero distance.

    Raises:
        TypeError: If ``k`` is not an integer.
        ValueError: If the point shape, point count, dtype, device, or values
            are invalid.

    Note:
        CUDA inputs require a CUDA-enabled FAISS installation. Neighbor search
        does not propagate gradients.
    """
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"k must be an integer, received {type(k).__name__}")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            f"Expected points shape (N, 3), received {tuple(points.shape)}"
        )
    if not 1 <= k < points.shape[0]:
        raise ValueError(
            f"k must satisfy 1 <= k < N; received k={k} and N={points.shape[0]}"
        )
    if points.dtype != torch.float32:
        raise ValueError(f"Expected points dtype float32, received {points.dtype}")
    if not torch.isfinite(points).all():
        raise ValueError("Points must contain only finite values")

    search_points = points.detach().contiguous()
    if points.device.type == "cuda":
        if faiss.get_num_gpus() < 1:
            raise RuntimeError("CUDA points require a CUDA-enabled FAISS installation")
        resources = faiss.StandardGpuResources()
        index = faiss.GpuIndexFlatL2(resources, 3)
    else:
        index = faiss.IndexFlatL2(3)

    index.add(search_points)

    squared_distances, indices = index.search(search_points, k + 1)
    neighbor_squared_distances = _exclude_self_and_select_neighbors(
        squared_distances,
        indices,
        k,
    )

    return neighbor_squared_distances.clamp_min(0).sqrt()
