import pytest
import torch

from gaussian_splatting.config import GaussianSplattingModelConfig
from gaussian_splatting.model import (
    GaussianSplattingModel,
    create_gaussian_splatting_model,
)


def test_initializes_trainable_gaussian_parameters() -> None:
    xyz = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    colors = torch.tensor([[1.0, 0.5, 0.0], [0.0, 0.25, 1.0]])

    model = GaussianSplattingModel((xyz, colors))

    assert model.num_gaussians == 2
    assert model.means.requires_grad
    assert model.colors.requires_grad
    assert model.quaternions.requires_grad
    assert model.opacity_logits.requires_grad
    assert model.log_scales.requires_grad
    assert model.log_scales.shape == (2, 3)
    assert model.dtype == xyz.dtype
    assert model.device == xyz.device
    assert model.opacity_logits.dtype == model.dtype
    assert model.opacity_logits.device == model.device
    torch.testing.assert_close(model.means, xyz)
    torch.testing.assert_close(model.colors, colors)
    torch.testing.assert_close(
        model.quaternions,
        torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
    )
    torch.testing.assert_close(model.opacities, torch.full((2, 1), 0.1))


def test_means_w_returns_world_space_parameter_with_gradient_connection() -> None:
    xyz = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    model = GaussianSplattingModel((xyz, torch.full((2, 3), 0.5)))

    means_w = model.means_w
    means_w.sum().backward()

    assert means_w is model.means
    assert means_w.shape == (2, 3)
    torch.testing.assert_close(means_w, xyz)
    torch.testing.assert_close(model.means.grad, torch.ones_like(xyz))


def test_opacities_are_constrained_and_differentiable() -> None:
    model = GaussianSplattingModel((torch.ones((2, 3)), torch.full((2, 3), 0.5)))

    with torch.no_grad():
        model.opacity_logits.fill_(20.0)
    model.opacities.sum().backward()

    assert torch.all((model.opacities >= 0) & (model.opacities <= 1))
    assert model.opacity_logits.grad is not None


def test_accepts_custom_initial_opacity() -> None:
    model = GaussianSplattingModel(
        (torch.ones((2, 3)), torch.full((2, 3), 0.5)),
        initial_opacity=0.25,
    )

    torch.testing.assert_close(model.opacities, torch.full((2, 1), 0.25))


def test_initializes_isotropic_log_scales_from_neighbor_rms_distance() -> None:
    xyz = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
    )
    model = GaussianSplattingModel((xyz, torch.full((4, 3), 0.5)))

    expected_scales = torch.tensor(
        [
            ((1.0 + 9.0 + 16.0) / 3.0) ** 0.5,
            ((1.0 + 4.0 + 9.0) / 3.0) ** 0.5,
            ((1.0 + 4.0 + 9.0) / 3.0) ** 0.5,
            ((1.0 + 9.0 + 16.0) / 3.0) ** 0.5,
        ]
    )
    expected = expected_scales.log().unsqueeze(1).expand(-1, 3)

    torch.testing.assert_close(model.log_scales, expected)


def test_duplicate_points_produce_finite_log_scales() -> None:
    xyz = torch.zeros((2, 3))

    model = GaussianSplattingModel((xyz, torch.full((2, 3), 0.5)))

    assert torch.isfinite(model.log_scales).all()


def test_scales_are_positive_and_differentiable() -> None:
    model = GaussianSplattingModel(
        (
            torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            torch.full((2, 3), 0.5),
        )
    )

    model.scales.sum().backward()

    assert model.scales.shape == (2, 3)
    assert torch.all(model.scales > 0)
    assert model.log_scales.grad is not None


def test_covariances_have_expected_shape_and_are_differentiable() -> None:
    model = GaussianSplattingModel(
        (
            torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            torch.full((2, 3), 0.5),
        )
    )

    model.covariances.sum().backward()

    assert model.covariances.shape == (2, 3, 3)
    assert model.log_scales.grad is not None
    assert model.quaternions.grad is not None


def test_covariances_w_returns_world_space_covariances() -> None:
    model = GaussianSplattingModel(
        (
            torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            torch.full((2, 3), 0.5),
        )
    )

    covariances_w = model.covariances_w

    assert covariances_w.shape == (2, 3, 3)
    torch.testing.assert_close(model.covariances, covariances_w)


def test_evaluate_colors_returns_direct_rgb_with_gradient_connection() -> None:
    colors = torch.tensor([[1.0, 0.5, 0.0], [0.0, 0.25, 1.0]])
    model = GaussianSplattingModel((torch.ones((2, 3)), colors))

    evaluated_colors = model.evaluate_colors(torch.randn((2, 3)))
    evaluated_colors.sum().backward()

    assert evaluated_colors is model.colors
    torch.testing.assert_close(evaluated_colors, colors)
    torch.testing.assert_close(model.colors.grad, torch.ones_like(colors))


def test_evaluate_base_colors_returns_direction_independent_rgb() -> None:
    colors = torch.tensor([[1.0, 0.5, 0.0], [0.0, 0.25, 1.0]])
    model = GaussianSplattingModel((torch.ones((2, 3)), colors))

    base_colors = model.evaluate_base_colors()

    assert base_colors is model.colors
    torch.testing.assert_close(base_colors, colors)


def test_appearance_parameters_exposes_named_rgb_parameter() -> None:
    model = GaussianSplattingModel((torch.ones((2, 3)), torch.full((2, 3), 0.5)))

    appearance_parameters = model.appearance_parameters

    assert set(appearance_parameters) == {"colors"}
    assert appearance_parameters["colors"] is model.colors


@pytest.mark.parametrize(
    ("view_directions_w", "error", "message"),
    [
        (torch.ones(3), ValueError, "view_directions_w shape"),
        (torch.ones((2, 3), dtype=torch.float64), ValueError, "same device and dtype"),
        (torch.ones((2, 3), dtype=torch.int64), TypeError, "floating-point dtype"),
        (
            torch.tensor([[float("nan"), 0.0, 0.0], [0.0, 0.0, 1.0]]),
            ValueError,
            "finite values",
        ),
    ],
)
def test_evaluate_colors_rejects_invalid_view_directions(
    view_directions_w: torch.Tensor,
    error: type[Exception],
    message: str,
) -> None:
    model = GaussianSplattingModel((torch.ones((2, 3)), torch.full((2, 3), 0.5)))

    with pytest.raises(error, match=message):
        model.evaluate_colors(view_directions_w)


def test_parameter_shape_validation_accepts_aligned_model() -> None:
    model = GaussianSplattingModel((torch.ones((2, 3)), torch.full((2, 3), 0.5)))

    model.validate_parameter_shapes()


def test_parameter_shape_validation_detects_misaligned_parameter() -> None:
    model = GaussianSplattingModel((torch.ones((2, 3)), torch.full((2, 3), 0.5)))
    model.quaternions = torch.nn.Parameter(torch.ones((1, 4)))

    with pytest.raises(
        RuntimeError,
        match=r"quaternions has shape \(1, 4\); expected \(2, 4\)",
    ):
        model.validate_parameter_shapes()


def test_state_summary_describes_model_parameters() -> None:
    model = GaussianSplattingModel(
        (
            torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            torch.full((2, 3), 0.5),
        ),
        initial_opacity=0.25,
    )

    summary = model.state_summary()

    assert summary["num_gaussians"] == 2
    assert summary["device"] == "cpu"
    assert summary["dtype"] == "float32"
    assert summary["trainable_parameter_count"] == 28
    assert summary["parameter_shapes"] == {
        "means": (2, 3),
        "colors": (2, 3),
        "quaternions": (2, 4),
        "opacity_logits": (2, 1),
        "log_scales": (2, 3),
    }
    assert summary["scale_range"] == pytest.approx((1.0, 1.0))
    assert summary["opacity_range"] == pytest.approx((0.25, 0.25))


@pytest.mark.parametrize("initial_opacity", [0.0, 1.0, -0.1, 1.1])
def test_model_config_rejects_invalid_initial_opacity(
    initial_opacity: float,
) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        GaussianSplattingModelConfig(initial_opacity=initial_opacity)


def test_model_config_rejects_invalid_device() -> None:
    with pytest.raises(ValueError, match="Invalid model device"):
        GaussianSplattingModelConfig(device="not-a-device")


def test_factory_moves_point_cloud_and_applies_config() -> None:
    config = GaussianSplattingModelConfig(initial_opacity=0.25, device="cpu")

    model = create_gaussian_splatting_model(
        (torch.ones((2, 3)), torch.full((2, 3), 0.5)),
        config,
    )

    assert model.device == torch.device("cpu")
    torch.testing.assert_close(model.opacities, torch.full((2, 1), 0.25))


def test_factory_auto_device_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    model = create_gaussian_splatting_model(
        (torch.ones((2, 3)), torch.full((2, 3), 0.5)),
        GaussianSplattingModelConfig(device="auto"),
    )

    assert model.device == torch.device("cpu")


def test_factory_rejects_unavailable_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA.*unavailable"):
        create_gaussian_splatting_model(
            (torch.ones((2, 3)), torch.full((2, 3), 0.5)),
            GaussianSplattingModelConfig(device="cuda"),
        )


@pytest.mark.parametrize("initial_opacity", [0.0, 1.0, -0.1, 1.1])
def test_rejects_invalid_initial_opacity(initial_opacity: float) -> None:
    model = GaussianSplattingModel((torch.ones((2, 3)), torch.full((2, 3), 0.5)))

    with pytest.raises(ValueError, match="between 0 and 1"):
        model._initialize_opacity_logits(initial_opacity)


def test_model_parameters_do_not_alias_input_tensors() -> None:
    xyz = torch.ones((2, 3))
    colors = torch.full((2, 3), 0.5)
    model = GaussianSplattingModel((xyz, colors))

    xyz.zero_()
    colors.zero_()

    torch.testing.assert_close(model.means, torch.ones((2, 3)))
    torch.testing.assert_close(model.colors, torch.full((2, 3), 0.5))


@pytest.mark.parametrize(
    ("xyz", "colors", "message"),
    [
        (torch.ones(3), torch.ones((1, 3)), "positions shape"),
        (torch.ones((1, 3)), torch.ones(3), "colors shape"),
        (torch.ones((2, 3)), torch.ones((1, 3)), "same shape"),
        (torch.empty((0, 3)), torch.empty((0, 3)), "at least two points"),
        (torch.ones((1, 3)), torch.ones((1, 3)), "at least two points"),
        (
            torch.ones((2, 3)),
            torch.tensor([[1.1, 0.0, 0.0], [0.5, 0.5, 0.5]]),
            "range",
        ),
        (
            torch.ones((2, 3), dtype=torch.float32),
            torch.ones((2, 3), dtype=torch.float64),
            "same dtype and device",
        ),
    ],
)
def test_rejects_invalid_point_clouds(
    xyz: torch.Tensor,
    colors: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        GaussianSplattingModel((xyz, colors))


def test_rejects_non_floating_tensors() -> None:
    with pytest.raises(TypeError, match="positions"):
        GaussianSplattingModel(
            (torch.ones((1, 3), dtype=torch.int64), torch.ones((1, 3)))
        )

    with pytest.raises(TypeError, match="colors"):
        GaussianSplattingModel(
            (torch.ones((1, 3)), torch.ones((1, 3), dtype=torch.int64))
        )
