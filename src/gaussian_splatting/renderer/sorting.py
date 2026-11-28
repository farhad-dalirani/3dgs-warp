import torch
import warp as wp

from gaussian_splatting.utils.warp_stream import warp_stream_for_tensor


def tile_ranges_from_sorted_ids(
    sorted_tile_ids: torch.Tensor,
    tile_count: int,
    *,
    validate_values: bool = True,
) -> torch.Tensor:
    """Build half-open ranges into a tile-sorted Gaussian array.

    Args:
        validate_values: Check tensor values, requiring CUDA synchronization.
            Set False only for trusted inputs; shape and dtype checks remain.
        sorted_tile_ids: Nondecreasing tile IDs with shape (M,) and dtype
            torch.int64.
        tile_count: Total number of tiles, including empty tiles.

    Returns:
        An integer tensor with shape (tile_count, 2). Row t contains
        [start, end) indices into the corresponding sorted Gaussian array.
        Empty tiles have start == end.

    Raises:
        TypeError: If sorted_tile_ids is not torch.int64 or
            tile_count is not an integer.
        ValueError: If an input shape or value is invalid, or tile IDs are not
            sorted in nondecreasing order.
    """
    if sorted_tile_ids.dtype != torch.int64:
        raise TypeError("sorted_tile_ids must have dtype torch.int64")
    if type(tile_count) is not int:
        raise TypeError("tile_count must be an integer")
    if sorted_tile_ids.ndim != 1:
        raise ValueError(
            "Expected sorted_tile_ids shape (M,), received "
            f"{tuple(sorted_tile_ids.shape)}"
        )
    if tile_count <= 0:
        raise ValueError("tile_count must be greater than zero")
    if validate_values and sorted_tile_ids.numel() > 0:
        if (
            torch.any(sorted_tile_ids < 0).item()
            or torch.any(sorted_tile_ids >= tile_count).item()
        ):
            raise ValueError("Tile IDs must lie inside the tile grid")
        if torch.any(sorted_tile_ids[1:] < sorted_tile_ids[:-1]).item():
            raise ValueError("sorted_tile_ids must be sorted in nondecreasing order")

    # Fixed-size search avoids bincount determining its output length on CUDA.
    # The start of the next tile is also the end of the current one.
    tile_boundaries = torch.arange(tile_count + 1, device=sorted_tile_ids.device)
    offsets = torch.searchsorted(sorted_tile_ids.contiguous(), tile_boundaries)
    return torch.stack((offsets[:-1], offsets[1:]), dim=1)


def sort_gaussians_by_tile_and_depth(
    tile_gaussian_pairs: torch.Tensor,
    gaussian_indices: torch.Tensor,
    depths_c: torch.Tensor,
    *,
    validate_values: bool = True,
) -> torch.Tensor:
    """Return the order that groups pairs by tile and increasing camera depth.

    gaussian_indices and depths_c are aligned: row i gives the
    global ID and camera-space depth of the same visible Gaussian. The global
    IDs in tile_gaussian_pairs are mapped back to those rows before a
    64-bit (tile_id, depth_bits) key is constructed.

    Args:
        validate_values: Check tensor values, requiring CUDA synchronization.
            Set False only for trusted inputs; shape and dtype checks remain.
        tile_gaussian_pairs: Integer tensor with shape (M, 2). Its columns
            contain row-major tile IDs and global Gaussian IDs, respectively.
        gaussian_indices: Unique global Gaussian IDs with shape (N,).
        depths_c: Positive, finite camera-space depths with shape (N,) and
            dtype torch.float32, aligned with gaussian_indices.

    Returns:
        An index tensor with shape (M,). Applying it to
        tile_gaussian_pairs orders rows first by tile ID and then from
        nearest to farthest depth within each tile.

    Raises:
        TypeError: If IDs are not torch.int64 or depths are not
            torch.float32.
        ValueError: If shapes, devices, IDs, or depths are invalid, or a pair
            references a Gaussian absent from gaussian_indices.
    """
    if tile_gaussian_pairs.dtype != torch.int64:
        raise TypeError("tile_gaussian_pairs must have dtype torch.int64")
    if gaussian_indices.dtype != torch.int64:
        raise TypeError("gaussian_indices must have dtype torch.int64")
    if depths_c.dtype != torch.float32:
        raise TypeError("depths_c must have dtype torch.float32")
    if tile_gaussian_pairs.ndim != 2 or tile_gaussian_pairs.shape[1] != 2:
        raise ValueError(
            "Expected tile_gaussian_pairs shape (M, 2), received "
            f"{tuple(tile_gaussian_pairs.shape)}"
        )
    if gaussian_indices.ndim != 1 or depths_c.ndim != 1:
        raise ValueError("gaussian_indices and depths_c must be one-dimensional")
    if gaussian_indices.shape != depths_c.shape:
        raise ValueError("gaussian_indices and depths_c must have the same shape")
    if not (tile_gaussian_pairs.device == gaussian_indices.device == depths_c.device):
        raise ValueError("All inputs must use the same device")
    if tile_gaussian_pairs.shape[0] == 0:
        return gaussian_indices.new_empty((0,))

    tile_ids, pair_gaussian_ids = tile_gaussian_pairs.unbind(dim=1)
    pair_gaussian_ids = pair_gaussian_ids.contiguous()
    if validate_values and (
        torch.any(tile_ids < 0).item() or torch.any(tile_ids >= 2**31).item()
    ):
        raise ValueError("Tile IDs must lie in the range [0, 2**31)")
    if gaussian_indices.numel() == 0:
        raise ValueError("Pairs cannot reference an empty Gaussian-index tensor")
    if validate_values and (
        not torch.isfinite(depths_c).all().item() or torch.any(depths_c <= 0).item()
    ):
        raise ValueError("depths_c must contain only positive, finite values")

    sorted_ids, sorted_positions = torch.sort(gaussian_indices)
    if validate_values and torch.any(sorted_ids[1:] == sorted_ids[:-1]).item():
        raise ValueError("gaussian_indices must contain unique global IDs")

    pair_positions = torch.searchsorted(sorted_ids, pair_gaussian_ids)
    bounded_positions = pair_positions.clamp(max=sorted_ids.numel() - 1)
    if (
        validate_values
        and torch.any(sorted_ids[bounded_positions] != pair_gaussian_ids).item()
    ):
        raise ValueError("A pair references a Gaussian absent from gaussian_indices")

    return sort_overlaps_by_tile_and_depth(
        tile_ids, sorted_positions[bounded_positions], depths_c
    )


def sort_overlaps_by_tile_and_depth(
    tile_ids: torch.Tensor,
    projected_rows: torch.Tensor,
    depths_c: torch.Tensor,
) -> torch.Tensor:
    """Order trusted overlaps by tile and depth using their projected rows.

    Tile IDs are nonnegative int64 values below 2**31, projected rows index
    depths_c, and depths are positive finite float32 values.
    """
    return torch.argsort(pack_tile_depth_keys(tile_ids, projected_rows, depths_c))


def pack_tile_depth_keys(
    tile_ids: torch.Tensor, projected_rows: torch.Tensor, depths_c: torch.Tensor
) -> torch.Tensor:
    """Pack the tile ID above the bits of each positive float32 depth."""
    pair_depths = depths_c[projected_rows]
    depth_bits = pair_depths.contiguous().view(torch.int32).to(torch.int64)
    return (tile_ids << 32) | (depth_bits & 0xFFFFFFFF)



def sort_tile_depth_keys(
    keys: torch.Tensor, tile_count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the overlap permutation and corresponding sorted tile IDs.

    Keys hold nonnegative tile IDs in the upper 32 bits and positive depth
    bits below. CUDA sorts the meaningful bits using Warp on PyTorch's
    current stream. The input keys stay available in their original order.

    Args:
        keys: Packed int64 keys, one per Gaussian-tile overlap.
        tile_count: Total number of tiles, including empty tiles.

    Returns:
        Original overlap positions in sorted order, followed by sorted
        int64 tile IDs. Equal CUDA keys retain their input order.
    """
    count = keys.numel()
    # The CUDA sorter uses 32-bit item counts and permutation values.
    if not keys.is_cuda or count < 2 or count > torch.iinfo(torch.int32).max:
        order = torch.argsort(keys)
        return order, keys[order] >> 32

    wp.init()
    key_buffer = keys.new_empty(2 * count)
    key_buffer[:count].copy_(keys)
    order_buffer = keys.new_empty(2 * count, dtype=torch.int32)
    torch.arange(count, out=order_buffer[:count])
    end_bit = 32 + (tile_count - 1).bit_length()
    with wp.ScopedStream(warp_stream_for_tensor(keys), sync_enter=False):
        wp.utils.radix_sort_pairs(
            wp.from_torch(key_buffer, requires_grad=False),
            wp.from_torch(order_buffer, requires_grad=False),
            count,
            end_bit=end_bit,
        )
    return order_buffer[:count], key_buffer[:count] >> 32
