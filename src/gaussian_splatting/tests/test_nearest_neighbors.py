import pytest
import torch

from gaussian_splatting.utils.nearest_neighbors import nearest_neighbor_distances


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"),
        ),
    ],
)
def test_knn_matches_reference_with_duplicates_and_outlier(device: str) -> None:
    points = (
        torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2048.0, 0.0, 0.0]],
            device=device,
        )
        .T.contiguous()
        .T.requires_grad_()
    )
    expected = torch.cdist(points.detach(), points.detach())
    expected.fill_diagonal_(torch.inf)

    for k in (1, 2, 3):
        distances = nearest_neighbor_distances(points, k=k)
        torch.testing.assert_close(distances, expected.topk(k, largest=False).values)
        assert not distances.requires_grad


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
