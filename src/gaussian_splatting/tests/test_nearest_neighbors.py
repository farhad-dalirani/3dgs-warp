import pytest
import torch

from gaussian_splatting.utils.nearest_neighbors import (
    _exclude_self_and_select_neighbors,
    nearest_neighbor_distances,
)


def test_excludes_exact_self_indices_and_keeps_duplicate_points() -> None:
    squared_distances = torch.tensor(
        [[0.0, 0.0, 4.0], [0.0, 0.0, 9.0], [0.0, 4.0, 9.0]]
    )
    indices = torch.tensor([[0, 1, 2], [0, 1, 2], [2, 0, 1]])

    selected = _exclude_self_and_select_neighbors(squared_distances, indices, k=2)

    torch.testing.assert_close(
        selected,
        torch.tensor([[0.0, 4.0], [0.0, 9.0], [4.0, 9.0]]),
    )


@pytest.mark.parametrize("k", [0, 3, -1])
def test_rejects_invalid_neighbor_count(k: int) -> None:
    with pytest.raises(ValueError, match="1 <= k < N"):
        nearest_neighbor_distances(torch.zeros((3, 3)), k=k)


def test_rejects_non_integer_neighbor_count() -> None:
    with pytest.raises(TypeError, match="integer"):
        nearest_neighbor_distances(torch.zeros((3, 3)), k=1.5)  # type: ignore[arg-type]


def test_rejects_invalid_point_shape() -> None:
    with pytest.raises(ValueError, match="points shape"):
        nearest_neighbor_distances(torch.zeros((4, 2)))


def test_rejects_non_float32_points() -> None:
    with pytest.raises(ValueError, match="dtype float32"):
        nearest_neighbor_distances(torch.zeros((4, 3), dtype=torch.float64))


def test_finds_nearest_neighbor_distances_on_cpu() -> None:
    points = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])

    distances = nearest_neighbor_distances(points, k=2)

    torch.testing.assert_close(
        distances,
        torch.tensor([[1.0, 3.0], [1.0, 2.0], [2.0, 3.0]]),
    )
