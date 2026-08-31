import pytest
import torch

from gaussian_splatting.config import RendererConfig
from gaussian_splatting.renderer.culling import Culling
from gaussian_splatting.renderer.factory import create_culling


def make_culling() -> Culling:
    return Culling(near_camera_threshold=0.2, determinant_epsilon=1e-8)


def test_indices_beyond_near_plane_returns_surviving_indices() -> None:
    means_c = torch.tensor(
        [
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 0.2],
            [1.0, 2.0, 0.21],
            [3.0, 4.0, 2.0],
        ]
    )

    surviving_indices = make_culling().indices_beyond_near_plane(means_c)

    torch.testing.assert_close(surviving_indices, torch.tensor([2, 3]))


def test_indices_beyond_near_plane_uses_renderer_config_threshold() -> None:
    culling = create_culling(RendererConfig(near_camera_threshold=1.0))
    means_c = torch.tensor([[0.0, 0.0, 0.9], [0.0, 0.0, 1.1]])

    surviving_indices = culling.indices_beyond_near_plane(means_c)

    torch.testing.assert_close(surviving_indices, torch.tensor([1]))


@pytest.mark.parametrize("shape", [(3,), (2, 2), (1, 3, 1)])
def test_indices_beyond_near_plane_rejects_invalid_shape(
    shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="means_c shape"):
        make_culling().indices_beyond_near_plane(torch.zeros(shape))


def test_indices_beyond_near_plane_rejects_integer_input() -> None:
    with pytest.raises(TypeError, match="floating-point dtype"):
        make_culling().indices_beyond_near_plane(torch.zeros((1, 3), dtype=torch.int64))


def test_indices_beyond_near_plane_rejects_non_finite_input() -> None:
    with pytest.raises(ValueError, match="finite values"):
        make_culling().indices_beyond_near_plane(torch.tensor([[0.0, 0.0, torch.nan]]))


def test_indices_with_invertible_covariances_preserves_original_indices() -> None:
    indices = torch.tensor([2, 5, 9, 12])
    covariances_px = torch.tensor(
        [
            [[2.0, 0.0], [0.0, 3.0]],
            [[1.0, 1.0], [1.0, 1.0]],
            [[float("nan"), 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1e-9]],
        ]
    )

    surviving_indices = make_culling().indices_with_invertible_covariances(
        indices,
        covariances_px,
    )

    torch.testing.assert_close(surviving_indices, torch.tensor([2]))


@pytest.mark.parametrize(
    ("indices", "covariances_px", "message"),
    [
        (
            torch.zeros((1, 1), dtype=torch.int64),
            torch.eye(2).unsqueeze(0),
            "gaussian_indices shape",
        ),
        (
            torch.zeros(1, dtype=torch.int64),
            torch.eye(3).unsqueeze(0),
            "covariances_px shape",
        ),
        (
            torch.zeros(2, dtype=torch.int64),
            torch.eye(2).unsqueeze(0),
            "same batch size",
        ),
    ],
)
def test_indices_with_invertible_covariances_rejects_invalid_shapes(
    indices: torch.Tensor,
    covariances_px: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        make_culling().indices_with_invertible_covariances(
            indices,
            covariances_px,
        )


def test_indices_with_invertible_covariances_rejects_invalid_dtypes() -> None:
    culling = make_culling()

    with pytest.raises(TypeError, match="gaussian_indices"):
        culling.indices_with_invertible_covariances(
            torch.zeros(1),
            torch.eye(2).unsqueeze(0),
        )
    with pytest.raises(TypeError, match="covariances_px"):
        culling.indices_with_invertible_covariances(
            torch.zeros(1, dtype=torch.int64),
            torch.eye(2, dtype=torch.int64).unsqueeze(0),
        )


def test_indices_covering_tiles_preserves_indices_with_non_empty_coverage() -> None:
    gaussian_indices = torch.tensor([2, 5, 9, 12])
    tile_coordinates_by_splat = [
        torch.tensor([[0, 0], [1, 0]]),
        torch.empty((0, 2), dtype=torch.int64),
        torch.tensor([[3, 2]]),
        torch.empty((0, 2), dtype=torch.int64),
    ]

    surviving_indices = make_culling().indices_covering_tiles(
        gaussian_indices,
        tile_coordinates_by_splat,
    )

    torch.testing.assert_close(surviving_indices, torch.tensor([2, 9]))


def test_indices_covering_tiles_rejects_mismatched_batch_size() -> None:
    with pytest.raises(ValueError, match="same batch size"):
        make_culling().indices_covering_tiles(
            torch.tensor([1, 2]),
            [torch.tensor([[0, 0]])],
        )


@pytest.mark.parametrize(
    ("tile_coordinates_by_splat", "error", "message"),
    [
        ((torch.tensor([[0, 0]]),), TypeError, "list of tensors"),
        ([torch.ones((1, 2))], TypeError, "torch.int64"),
        ([torch.ones(2, dtype=torch.int64)], ValueError, "shape \\(K, 2\\)"),
    ],
)
def test_indices_covering_tiles_rejects_invalid_tile_collections(
    tile_coordinates_by_splat: object,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        make_culling().indices_covering_tiles(
            torch.tensor([1]),
            tile_coordinates_by_splat,  # type: ignore[arg-type]
        )


def test_indices_covering_tiles_rejects_invalid_indices() -> None:
    culling = make_culling()

    with pytest.raises(TypeError, match="gaussian_indices"):
        culling.indices_covering_tiles(torch.ones(1), [])
    with pytest.raises(ValueError, match="gaussian_indices shape"):
        culling.indices_covering_tiles(
            torch.ones((1, 1), dtype=torch.int64),
            [torch.tensor([[0, 0]])],
        )


@pytest.mark.parametrize("epsilon", [-1.0, float("inf"), float("nan")])
def test_indices_with_invertible_covariances_rejects_invalid_epsilon(
    epsilon: float,
) -> None:
    with pytest.raises(ValueError, match="determinant_epsilon"):
        Culling(near_camera_threshold=0.2, determinant_epsilon=epsilon)


@pytest.mark.parametrize("threshold", [0.0, -0.1, float("inf"), float("nan")])
def test_renderer_config_rejects_invalid_near_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="near_camera_threshold"):
        RendererConfig(near_camera_threshold=threshold)


@pytest.mark.parametrize("threshold", [0.0, -0.1, float("inf"), float("nan")])
def test_culling_rejects_invalid_near_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="near_camera_threshold"):
        Culling(near_camera_threshold=threshold, determinant_epsilon=1e-8)


def test_create_culling_uses_default_renderer_config() -> None:
    culling = create_culling()

    assert culling.near_camera_threshold == RendererConfig().near_camera_threshold
    assert culling.determinant_epsilon == RendererConfig().determinant_epsilon


def test_renderer_config_exposes_projection_stability_controls() -> None:
    config = RendererConfig()

    assert config.guard_band_factor == 1.3
    assert config.minimum_variance_px == 0.3
    assert config.determinant_epsilon == 1e-8


@pytest.mark.parametrize("epsilon", [-1.0, float("inf"), float("nan")])
def test_renderer_config_rejects_invalid_determinant_epsilon(epsilon: float) -> None:
    with pytest.raises(ValueError, match="determinant_epsilon"):
        RendererConfig(determinant_epsilon=epsilon)


@pytest.mark.parametrize("factor", [0.0, -0.1, float("inf"), float("nan")])
def test_renderer_config_rejects_invalid_guard_band_factor(factor: float) -> None:
    with pytest.raises(ValueError, match="guard_band_factor"):
        RendererConfig(guard_band_factor=factor)


@pytest.mark.parametrize("variance", [-0.1, float("inf"), float("nan")])
def test_renderer_config_rejects_invalid_minimum_variance(variance: float) -> None:
    with pytest.raises(ValueError, match="minimum_variance_px"):
        RendererConfig(minimum_variance_px=variance)
