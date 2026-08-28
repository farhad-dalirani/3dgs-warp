from unittest.mock import Mock

import numpy as np
import pytest
import torch

from gaussian_splatting.model import GaussianSplattingModel
from gaussian_splatting.visualization import Visualizer


def _initial_model() -> GaussianSplattingModel:
    return GaussianSplattingModel(
        (
            torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            torch.tensor([[1.0, 0.5, 0.0], [0.0, 0.25, 1.0]]),
        ),
        initial_opacity=0.25,
    )


def test_logs_initialized_gaussian_model(monkeypatch: pytest.MonkeyPatch) -> None:
    ellipsoids = Mock()
    ellipsoids_constructor = Mock(return_value=ellipsoids)
    log = Mock()
    set_time = Mock()
    monkeypatch.setattr(
        "gaussian_splatting.visualization.visualizer.rr.Ellipsoids3D",
        ellipsoids_constructor,
    )
    monkeypatch.setattr("gaussian_splatting.visualization.visualizer.rr.log", log)
    monkeypatch.setattr(
        "gaussian_splatting.visualization.visualizer.rr.set_time",
        set_time,
    )

    model = _initial_model()
    evaluate_base_colors = Mock(wraps=model.evaluate_base_colors)
    monkeypatch.setattr(model, "evaluate_base_colors", evaluate_base_colors)
    visualizer = object.__new__(Visualizer)
    visualizer.log_gaussian_model(model, step=12)

    set_time.assert_called_once_with("training_step", sequence=12)
    log.assert_called_once_with("world/gaussians", ellipsoids)
    arguments = ellipsoids_constructor.call_args.kwargs
    np.testing.assert_allclose(
        arguments["centers"],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    )
    np.testing.assert_allclose(arguments["half_sizes"], np.ones((2, 3)))
    np.testing.assert_allclose(
        arguments["quaternions"],
        [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
    )
    np.testing.assert_array_equal(
        arguments["colors"],
        [[255, 128, 0, 64], [0, 64, 255, 64]],
    )
    evaluate_base_colors.assert_called_once_with()


def test_rejects_negative_gaussian_visualization_step() -> None:
    visualizer = object.__new__(Visualizer)

    with pytest.raises(ValueError, match="non-negative"):
        visualizer.log_gaussian_model(_initial_model(), step=-1)


def test_logs_colmap_points_as_static(monkeypatch: pytest.MonkeyPatch) -> None:
    log = Mock()
    monkeypatch.setattr("gaussian_splatting.visualization.visualizer.rr.log", log)
    visualizer = object.__new__(Visualizer)
    visualizer.max_colmap_points = None
    visualizer.colmap_point_radius = 0.01

    visualizer.log_colmap_sparse_points(
        xyz=np.array([[0.0, 0.0, 0.0]]),
        rgb=np.array([[255, 0, 0]], dtype=np.uint8),
    )

    assert log.call_args.kwargs["static"] is True


def test_can_log_dataset_without_sparse_points() -> None:
    dataset = Mock()
    dataset.points3D = {1: {"xyz": np.zeros(3), "rgb": np.zeros(3)}}
    visualizer = object.__new__(Visualizer)
    visualizer.log_colmap_sparse_points = Mock()
    visualizer._log_dataset_cameras = Mock()

    visualizer.log_dataset(dataset, include_sparse_points=False)

    visualizer.log_colmap_sparse_points.assert_not_called()
    visualizer._log_dataset_cameras.assert_called_once_with(dataset)
