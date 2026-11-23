from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch
from PIL import Image

from gaussian_splatting.config import VisualizerConfig
from gaussian_splatting.data.camera import Camera
from gaussian_splatting.visualization import Visualizer


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Stand in for Viser's socket server while inspecting its scene calls."""
    server = Mock()
    monkeypatch.setattr(
        "gaussian_splatting.visualization.visualizer.viser.ViserServer",
        Mock(return_value=server),
    )
    return server


def test_shows_sparse_points_and_split_camera_images(
    server: Mock, tmp_path: Path
) -> None:
    path = tmp_path / "image.png"
    Image.new("RGB", (80, 40), (255, 0, 0)).save(path)
    camera = Camera(
        width=80,
        height=40,
        fx=50.0,
        fy=50.0,
        cx=40.0,
        cy=20.0,
        rotation=torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        translation=torch.tensor([1.0, 2.0, 3.0]),
    )
    dataset = Mock(
        image_ids=(1, 2),
        train_image_ids=(1,),
        test_image_ids=(2,),
        image_paths={path.name: path},
    )
    positions = torch.tensor([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]])
    colors = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    dataset.get_point_cloud.return_value = positions, colors
    dataset.get_camera.return_value = camera
    dataset.get_registered_image.return_value = {"name": path.name}
    config = VisualizerConfig(max_colmap_points=1, max_image_size=20)

    assert Visualizer(config).show_dataset(dataset) == 1

    cloud = server.scene.add_point_cloud.call_args.kwargs
    assert cloud["points"].shape == (1, 3)
    point_index = (positions.numpy() == cloud["points"][0]).all(axis=1)
    np.testing.assert_array_equal(cloud["colors"], colors.numpy()[point_index])
    train, test = server.scene.add_camera_frustum.call_args_list
    assert train.args == ("/colmap/train/1",)
    assert test.args == ("/colmap/test/2",)
    assert train.kwargs["color"] == config.train_camera_color
    assert test.kwargs["color"] == config.test_camera_color
    assert train.kwargs["fov"] == pytest.approx(float(camera.fov[1]))
    assert train.kwargs["aspect"] == 2.0
    np.testing.assert_allclose(train.kwargs["position"], [-2.0, 1.0, -3.0])
    np.testing.assert_allclose(
        train.kwargs["wxyz"], np.sqrt(0.5) * np.array([1, 0, 0, -1])
    )
    assert train.kwargs["image"].shape == (10, 20, 4)
    np.testing.assert_array_equal(train.kwargs["image"][0, 0], [255, 0, 0, 191])


def test_frustum_click_moves_only_the_clicking_client(server: Mock) -> None:
    visualizer = Visualizer(VisualizerConfig())
    client = MagicMock()
    frustum = Mock(position=(1, 2, 3), wxyz=(1, 0, 0, 0), fov=0.8)

    visualizer._jump_to_camera(Mock(client=client, target=frustum))

    assert client.camera.position == frustum.position
    assert client.camera.wxyz == frustum.wxyz
    assert client.camera.fov == frustum.fov
    server.get_clients.assert_not_called()


def test_saves_standalone_html(server: Mock, tmp_path: Path) -> None:
    server.scene.as_html.return_value = "<html>Dataset snapshot</html>"
    visualizer = Visualizer(VisualizerConfig(output_dir=tmp_path / "exports"))

    path = visualizer.save_html()

    assert path.parent == tmp_path / "exports"
    assert path.suffix == ".html"
    assert path.read_text(encoding="utf-8") == "<html>Dataset snapshot</html>"
