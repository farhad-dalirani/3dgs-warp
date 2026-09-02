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


def test_invertible_covariance_mask_selects_valid_rows() -> None:
    covariances_px = torch.tensor(
        [
            [[2.0, 0.0], [0.0, 3.0]],
            [[1.0, 1.0], [1.0, 1.0]],
            [[float("nan"), 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1e-9]],
        ]
    )

    valid = make_culling().invertible_covariance_mask(covariances_px)

    assert valid.dtype == torch.bool
    torch.testing.assert_close(valid, torch.tensor([True, False, False, False]))


@pytest.mark.parametrize(
    "covariances_px",
    [
        torch.eye(2),
        torch.eye(3).unsqueeze(0),
        torch.ones((1, 2, 3)),
    ],
)
def test_invertible_covariance_mask_rejects_invalid_shapes(
    covariances_px: torch.Tensor,
) -> None:
    with pytest.raises(ValueError, match="covariances_px shape"):
        make_culling().invertible_covariance_mask(covariances_px)


def test_invertible_covariance_mask_rejects_invalid_dtype() -> None:
    with pytest.raises(TypeError, match="covariances_px"):
        make_culling().invertible_covariance_mask(
            torch.eye(2, dtype=torch.int64).unsqueeze(0),
        )


def test_tile_coverage_mask_selects_non_empty_coverage() -> None:
    gaussian_indices = torch.tensor([2, 5, 9, 12])
    tile_coordinates_by_splat = [
        torch.tensor([[0, 0], [1, 0]]),
        torch.empty((0, 2), dtype=torch.int64),
        torch.tensor([[3, 2]]),
        torch.empty((0, 2), dtype=torch.int64),
    ]

    mask = make_culling().tile_coverage_mask(
        gaussian_indices,
        tile_coordinates_by_splat,
    )

    assert mask.dtype == torch.bool
    torch.testing.assert_close(mask, torch.tensor([True, False, True, False]))


def test_tile_coverage_mask_rejects_mismatched_batch_size() -> None:
    with pytest.raises(ValueError, match="same batch size"):
        make_culling().tile_coverage_mask(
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
def test_tile_coverage_mask_rejects_invalid_tile_collections(
    tile_coordinates_by_splat: object,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        make_culling().tile_coverage_mask(
            torch.tensor([1]),
            tile_coordinates_by_splat,  # type: ignore[arg-type]
        )


def test_tile_coverage_mask_rejects_invalid_indices() -> None:
    culling = make_culling()

    with pytest.raises(TypeError, match="gaussian_indices"):
        culling.tile_coverage_mask(torch.ones(1), [])
    with pytest.raises(ValueError, match="gaussian_indices shape"):
        culling.tile_coverage_mask(
            torch.ones((1, 1), dtype=torch.int64),
            [torch.tensor([[0, 0]])],
        )


@pytest.mark.parametrize("epsilon", [-1.0, float("inf"), float("nan")])
def test_invertible_covariance_mask_rejects_invalid_epsilon(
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
    assert config.minimum_alpha == 1.0 / 255.0
    assert config.maximum_alpha == 0.99
    assert config.minimum_transmittance == 1e-4
    assert config.determinant_epsilon == 1e-8
    assert config.tile_size == 16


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


@pytest.mark.parametrize("tile_size", [0, -1])
def test_renderer_config_rejects_non_positive_tile_size(tile_size: int) -> None:
    with pytest.raises(ValueError, match="tile_size"):
        RendererConfig(tile_size=tile_size)


@pytest.mark.parametrize("tile_size", [16.0, True])
def test_renderer_config_rejects_non_integer_tile_size(tile_size: object) -> None:
    with pytest.raises(TypeError, match="tile_size"):
        RendererConfig(tile_size=tile_size)  # type: ignore[arg-type]


@pytest.mark.parametrize("minimum_alpha", [-0.1, 1.1, float("inf"), float("nan")])
def test_renderer_config_rejects_invalid_minimum_alpha(
    minimum_alpha: float,
) -> None:
    with pytest.raises(ValueError, match="minimum_alpha"):
        RendererConfig(minimum_alpha=minimum_alpha)


@pytest.mark.parametrize("maximum_alpha", [-0.1, 1.1, float("inf"), float("nan")])
def test_renderer_config_rejects_invalid_maximum_alpha(
    maximum_alpha: float,
) -> None:
    with pytest.raises(ValueError, match="maximum_alpha"):
        RendererConfig(maximum_alpha=maximum_alpha)


def test_renderer_config_rejects_minimum_alpha_above_maximum() -> None:
    with pytest.raises(ValueError, match="must not exceed"):
        RendererConfig(minimum_alpha=0.5, maximum_alpha=0.25)


@pytest.mark.parametrize(
    "minimum_transmittance",
    [-0.1, 1.1, float("inf"), float("nan")],
)
def test_renderer_config_rejects_invalid_minimum_transmittance(
    minimum_transmittance: float,
) -> None:
    with pytest.raises(ValueError, match="minimum_transmittance"):
        RendererConfig(minimum_transmittance=minimum_transmittance)
