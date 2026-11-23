import struct
from pathlib import Path

import torch
from PIL import Image

from gaussian_splatting.cli.main import main
from gaussian_splatting.config import DatasetConfig
from gaussian_splatting.data import create_colmap_dataset
from gaussian_splatting.model import GaussianSplattingModel
from gaussian_splatting.renderer.factory import create_renderer
from gaussian_splatting.training.losses import l1_dssim_loss


def test_training_cli_fits_and_saves_gaussians(tmp_path: Path) -> None:
    """Exercise COLMAP loading, resolution and SH schedules, and model I/O."""
    images = tmp_path / "images"
    sparse = tmp_path / "sparse" / "0"
    images.mkdir()
    sparse.mkdir(parents=True)
    (sparse / "cameras.bin").write_bytes(
        struct.pack("<QiiQQdddd", 1, 1, 1, 19, 15, 13.0, 13.0, 9.5, 7.5)
    )

    image_records = []
    for image_id, translation in ((3, 0.0), (8, 0.2)):
        name = f"{image_id}.png"
        Image.new("RGB", (19, 15)).save(images / name)
        image_records.append(
            struct.pack("<i7di", image_id, 1.0, 0, 0, 0, translation, 0, 0, 1)
            + name.encode()
            + b"\0"
            + struct.pack("<Q", 0)
        )
    (sparse / "images.bin").write_bytes(
        struct.pack("<Q", len(image_records)) + b"".join(image_records)
    )
    (sparse / "points3D.bin").write_bytes(
        struct.pack("<Q", 2)
        + struct.pack("<QdddBBBdQ", 1, -0.3, 0, 2, 220, 200, 180, 0, 0)
        + struct.pack("<QdddBBBdQ", 2, 0.3, 0, 2, 200, 220, 180, 0, 0)
    )

    output_path = tmp_path / "output" / "model.pt"
    assert (
        main(
            [
                "train",
                str(tmp_path),
                "--device",
                "cpu",
                "--test-fraction",
                "0",
                "--iterations",
                "8",
                "--resolution-warmup-steps",
                "1",
                "2",
                "--max-sh-degree",
                "1",
                "--sh-degree-interval",
                "4",
                "--output-path",
                str(output_path),
                "--no-progress",
            ]
        )
        == 0
    )

    trained_model, _ = GaussianSplattingModel.load(output_path)
    assert trained_model.active_sh_degree == 1
    assert trained_model.num_gaussians == 2
    assert torch.count_nonzero(trained_model.sh_rest) > 0

    dataset = create_colmap_dataset(DatasetConfig(tmp_path, test_fraction=0.0))
    initial_model = GaussianSplattingModel(dataset.get_point_cloud(), max_sh_degree=1)
    renderer = create_renderer()
    with torch.no_grad():
        for sample in dataset.iter_split("train"):
            initial = renderer.render(sample.camera, initial_model)
            trained = renderer.render(sample.camera, trained_model)
            assert l1_dssim_loss(sample.pixels, trained, 0.2) < l1_dssim_loss(
                sample.pixels, initial, 0.2
            )


def test_dssim_uses_zero_padded_local_statistics() -> None:
    """Check the analytical SSIM of a one-pixel black and white image pair."""
    target = torch.zeros(3, 1, 1, dtype=torch.float64)
    prediction = torch.ones_like(target, requires_grad=True)
    gaussian = torch.exp(-0.5 * (torch.arange(-5, 6, dtype=target.dtype) / 1.5) ** 2)
    center_weight = (1 / gaussian.sum()).square()
    luminance = 0.01**2 / (center_weight.square() + 0.01**2)
    contrast = 0.03**2 / (center_weight * (1 - center_weight) + 0.03**2)

    loss = l1_dssim_loss(target, prediction, 1.0)
    torch.testing.assert_close(loss, 1 - luminance * contrast)
    loss.backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()
