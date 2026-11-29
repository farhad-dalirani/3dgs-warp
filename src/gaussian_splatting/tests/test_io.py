from pathlib import Path
from typing import BinaryIO

import numpy as np
import pytest
import torch

from gaussian_splatting.data.camera import Camera
from gaussian_splatting.model import GaussianSplattingModel


def make_model() -> GaussianSplattingModel:
    model = GaussianSplattingModel(
        (
            torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
            torch.tensor([[0.2, 0.3, 0.4], [0.6, 0.7, 0.8]]),
        )
    )
    with torch.no_grad():
        model.log_scales.add_(0.25)
        model.opacity_logits.sub_(0.5)
        model.quaternions[:, 1] = 0.1
    return model


def test_save_and_load_gaussian_model_round_trip(tmp_path: Path) -> None:
    model = make_model()
    with torch.no_grad():
        model.sh_rest.fill_(0.05)
    model.set_active_sh_degree(2)
    path = tmp_path / "nested" / "model.pt"

    model.save(path)
    loaded, camera = GaussianSplattingModel.load(path)

    assert path.is_file()
    assert camera is None
    assert loaded.device == torch.device("cpu")
    assert loaded.active_sh_degree == 2
    assert loaded.max_sh_degree == 3
    for name, expected in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], expected)
        assert loaded.state_dict()[name].data_ptr() != expected.data_ptr()


def test_failed_model_save_preserves_previous_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the previous model if writing a replacement fails."""
    model = make_model()
    path = tmp_path / "model.pt"
    model.save(path)
    original_bytes = path.read_bytes()

    def fail_save(_artifact: object, file: BinaryIO) -> None:
        file.write(b"partial model")
        raise OSError("write failed")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="write failed"):
        model.save(path)

    assert path.read_bytes() == original_bytes
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("missing_parameter", ["sh_dc", "sh_rest"])
def test_load_requires_sh_coefficients(tmp_path: Path, missing_parameter: str) -> None:
    """Require both SH parameter tensors in a saved model."""
    parameters = make_model().state_dict()
    del parameters[missing_parameter]
    path = tmp_path / "missing_sh.pt"
    torch.save(
        {
            "artifact_type": "gaussian_splatting_model",
            "active_sh_degree": 0,
            "parameter_state": parameters,
        },
        path,
    )

    with pytest.raises(KeyError, match=missing_parameter):
        GaussianSplattingModel.load(path)


def test_load_gaussian_model_rejects_wrong_artifact_type(tmp_path) -> None:
    path = tmp_path / "invalid.pt"
    torch.save(
        {"artifact_type": "other", "parameter_state": {}},
        path,
    )

    with pytest.raises(ValueError, match="artifact type"):
        GaussianSplattingModel.load(path)


def test_model_methods_round_trip_optional_camera(tmp_path) -> None:
    model = make_model()
    camera = Camera(
        width=640,
        height=480,
        fx=500.0,
        fy=501.0,
        cx=320.0,
        cy=240.0,
        rotation=torch.eye(3),
        translation=torch.tensor([1.0, 2.0, 3.0]),
    )
    path = tmp_path / "model_with_camera.pt"

    model.save(path, camera=camera)
    loaded, loaded_camera = GaussianSplattingModel.load(path)

    assert isinstance(loaded, GaussianSplattingModel)
    assert loaded_camera is not None
    assert loaded_camera.width == camera.width
    assert loaded_camera.height == camera.height
    assert loaded_camera.fx == camera.fx
    assert loaded_camera.fy == camera.fy
    assert loaded_camera.cx == camera.cx
    assert loaded_camera.cy == camera.cy
    torch.testing.assert_close(loaded_camera.rotation, camera.rotation)
    torch.testing.assert_close(loaded_camera.translation, camera.translation)


def test_export_gaussian_splat_ply(tmp_path: Path) -> None:
    """Verify the GraphDeco vertex layout and inactive SH handling."""
    model = make_model()
    model.set_active_sh_degree(1)
    with torch.no_grad():
        model.sh_rest.copy_(torch.arange(model.sh_rest.numel()).view_as(model.sh_rest))
    path = tmp_path / "model.ply"
    model.save_ply(path)

    header, payload = path.read_bytes().split(b"end_header\n", 1)
    lines = header.decode("ascii").splitlines()
    assert lines[:3] == ["ply", "format binary_little_endian 1.0", "element vertex 2"]
    names = [line.removeprefix("property float ") for line in lines[3:]]
    vertices = np.frombuffer(payload, dtype=[(name, "<f4") for name in names])
    assert len(vertices) == 2
    np.testing.assert_array_equal(vertices["x"], model.means[:, 0].detach().numpy())
    np.testing.assert_array_equal(
        vertices["opacity"], model.opacity_logits[:, 0].detach().numpy()
    )
    np.testing.assert_array_equal(
        vertices["scale_2"], model.log_scales[:, 2].detach().numpy()
    )
    np.testing.assert_array_equal(
        vertices["rot_1"], model.quaternions[:, 1].detach().numpy()
    )
    for channel in range(3):
        for coefficient in range(15):
            field = vertices[f"f_rest_{channel * 15 + coefficient}"]
            if coefficient < 3:
                expected = model.sh_rest[:, coefficient, channel].detach().numpy()
                np.testing.assert_array_equal(field, expected)
            else:
                np.testing.assert_array_equal(field, 0.0)
