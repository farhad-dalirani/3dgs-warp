import pytest
import torch

from gaussian_splatting.renderer.sorting import (
    sort_gaussians_by_tile_and_depth,
    sort_tile_depth_keys,
    tile_ranges_from_sorted_ids,
)


def test_tile_ranges_include_empty_tiles() -> None:
    ranges = tile_ranges_from_sorted_ids(
        sorted_tile_ids=torch.tensor([0, 0, 2, 2, 2, 4]),
        tile_count=5,
    )

    torch.testing.assert_close(
        ranges,
        torch.tensor([[0, 2], [2, 2], [2, 5], [5, 5], [5, 6]]),
    )


def test_tile_ranges_are_empty_when_there_are_no_gaussians() -> None:
    ranges = tile_ranges_from_sorted_ids(
        sorted_tile_ids=torch.empty((0,), dtype=torch.int64),
        tile_count=3,
    )

    torch.testing.assert_close(ranges, torch.zeros((3, 2), dtype=torch.int64))


def test_tile_ranges_reject_unsorted_ids() -> None:
    with pytest.raises(ValueError, match="nondecreasing"):
        tile_ranges_from_sorted_ids(torch.tensor([0, 2, 1]), tile_count=3)


def test_sorts_by_tile_then_depth_using_global_gaussian_ids() -> None:
    pairs = torch.tensor([[1, 10], [0, 42], [1, 42], [0, 7]])
    global_ids = torch.tensor([42, 7, 10])
    depths = torch.tensor([3.0, 1.0, 2.0])

    order = sort_gaussians_by_tile_and_depth(pairs, global_ids, depths)

    torch.testing.assert_close(order, torch.tensor([3, 1, 0, 2]))
    torch.testing.assert_close(
        pairs[order],
        torch.tensor([[0, 7], [0, 42], [1, 10], [1, 42]]),
    )


def test_supports_a_gaussian_duplicated_across_tiles() -> None:
    pairs = torch.tensor([[2, 8], [0, 8], [1, 8]])

    order = sort_gaussians_by_tile_and_depth(
        pairs,
        gaussian_indices=torch.tensor([8]),
        depths_c=torch.tensor([2.0]),
    )

    torch.testing.assert_close(order, torch.tensor([1, 2, 0]))


def test_returns_empty_order_for_no_pairs() -> None:
    order = sort_gaussians_by_tile_and_depth(
        torch.empty((0, 2), dtype=torch.int64),
        gaussian_indices=torch.empty((0,), dtype=torch.int64),
        depths_c=torch.empty((0,), dtype=torch.float32),
    )

    assert order.shape == (0,)
    assert order.dtype == torch.int64


def test_rejects_pair_with_unknown_global_gaussian_id() -> None:
    with pytest.raises(ValueError, match="absent"):
        sort_gaussians_by_tile_and_depth(
            torch.tensor([[0, 99]]),
            gaussian_indices=torch.tensor([7]),
            depths_c=torch.tensor([1.0]),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_warp_tile_sort_preserves_ties_on_pytorch_stream() -> None:
    """Sort packed depth keys stably on a non-default CUDA stream."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        tiles = torch.tensor([4, 1, 4, 1, 4, 0], device="cuda")
        depths = torch.tensor([1.0, 3.0, 0.5, 3.0, 1.0, 4.0], device="cuda")
        keys = (tiles << 32) | depths.view(torch.int32).long()
        order, sorted_tiles = sort_tile_depth_keys(keys, tile_count=5)
        expected = torch.argsort(keys, stable=True)

    stream.synchronize()
    torch.testing.assert_close(order.long(), expected)
    torch.testing.assert_close(sorted_tiles, tiles[expected])
