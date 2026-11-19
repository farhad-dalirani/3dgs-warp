import torch
import warp as wp


@wp.kernel(enable_backward=False)
def _nearest_neighbor_distances(
    bvh: wp.uint64,
    points: wp.array(dtype=wp.vec3),
    initial_radius: float,
    distances: wp.array2d(dtype=float),
):
    row = wp.tid()
    point = points[row]
    k = distances.shape[1]
    radius = initial_radius

    for attempt in range(9):
        for rank in range(k):
            distances[row, rank] = wp.inf

        extent = wp.vec3(radius)
        if attempt == 8:
            # Bound the number of queries for sparse outliers or large k.
            extent = wp.vec3(wp.inf)
        query = wp.bvh_query_aabb(bvh, point - extent, point + extent)
        index = int(0)
        while wp.bvh_query_next(query, index):
            if index != row:
                delta = wp.vec3d(point) - wp.vec3d(points[index])
                distance = float(wp.length(delta))
                if distance < distances[row, k - 1]:
                    rank = k - 1
                    while rank > 0 and distance < distances[row, rank - 1]:
                        distances[row, rank] = distances[row, rank - 1]
                        rank -= 1
                    distances[row, rank] = distance

        # Points outside the box cannot improve the result. Leave margin
        # for rounding in the box bounds and stored distances.
        if distances[row, k - 1] <= radius * 0.5:
            break
        radius *= 2.0


def nearest_neighbor_distances(
    points: torch.Tensor,
    k: int = 3,
) -> torch.Tensor:
    """Find Euclidean distances to each point's nearest neighbors with Warp.

    Args:
        points: Contiguous or non-contiguous CPU or CUDA ``float32`` tensor
            with shape ``(N, 3)`` containing 3D point positions. The tensor is
            detached because neighbor search is not differentiable.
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
        Neighbor search does not propagate gradients.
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

    if points.device.type not in ("cpu", "cuda"):
        raise ValueError(f"Expected CPU or CUDA points, received {points.device}")

    search_points = points.detach().contiguous()
    lower, upper = torch.aminmax(search_points, dim=0)
    span = (upper.double() - lower.double()).max().item()
    radius = min(
        max(
            span * (k / len(search_points)) ** (1 / 3), torch.finfo(torch.float32).tiny
        ),
        torch.finfo(torch.float32).max,
    )

    wp.init()
    device = wp.device_from_torch(points.device)
    stream = (
        wp.stream_from_torch(torch.cuda.current_stream(points.device))
        if points.is_cuda
        else None
    )
    positions = wp.from_torch(search_points, dtype=wp.vec3, requires_grad=False)
    distances = torch.empty((len(points), k), dtype=points.dtype, device=points.device)
    with wp.ScopedStream(stream):
        bvh = wp.Bvh(positions, positions)
        wp.launch(
            _nearest_neighbor_distances,
            dim=len(points),
            inputs=[bvh.id, positions, radius],
            outputs=[wp.from_torch(distances, requires_grad=False)],
            device=device,
        )
        if stream is not None:
            # The BVH must stay alive until the queries finish.
            wp.synchronize_stream(stream)
    return distances
