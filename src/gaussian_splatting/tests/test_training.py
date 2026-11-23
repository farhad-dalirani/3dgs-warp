import struct
from pathlib import Path

import pytest
import torch
from PIL import Image

from gaussian_splatting.cli.main import main
from gaussian_splatting.config import DatasetConfig, OptimizationConfig
from gaussian_splatting.data import create_colmap_dataset
from gaussian_splatting.model import GaussianSplattingModel
from gaussian_splatting.renderer.factory import create_renderer
from gaussian_splatting.training.densification import (
    DensityStatistics,
    densify_and_prune,
)
from gaussian_splatting.training.losses import l1_dssim_loss
from gaussian_splatting.training.optimization import create_optimizer
from gaussian_splatting.training.optimizer_state import reset_opacity


@pytest.mark.parametrize("adaptive_density", [False, True])
def test_training_cli_fits_and_saves_gaussians(
    tmp_path: Path, adaptive_density: bool
) -> None:
    """Exercise COLMAP loading, scheduled splitting, and model I/O."""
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
    density_args = (
        [
            "--densify-from-iter",
            "0",
            "--densify-until-iter",
            "2",
            "--densification-interval",
            "1",
            "--densify-grad-threshold",
            "1e-12",
        ]
        if adaptive_density
        else ["--no-adaptive-density"]
    )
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
                *density_args,
            ]
        )
        == 0
    )

    trained_model, _ = GaussianSplattingModel.load(output_path)
    assert trained_model.active_sh_degree == 1
    assert trained_model.num_gaussians == (4 if adaptive_density else 2)
    assert torch.count_nonzero(trained_model.sh_rest) > 0

    if adaptive_density:
        return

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


def test_density_control_remaps_adam_rows_and_resets_opacity() -> None:
    """Exercise cloning, splitting, opacity and size pruning, and Adam state."""
    means = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    scales = torch.tensor([0.005, 0.08, 0.005, 0.005, 0.15, 0.005])
    opacities = torch.tensor([0.1, 0.1, 0.002, 0.1, 0.1, 0.007])
    model = GaussianSplattingModel.from_parameter_state(
        {
            "means": means,
            "log_scales": scales.log()[:, None].expand(-1, 3).contiguous(),
            "opacity_logits": opacities.logit()[:, None],
            "quaternions": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(6, 1),
            "sh_dc": torch.ones((6, 1, 3)),
            "sh_rest": torch.zeros((6, 0, 3)),
        }
    )
    config = OptimizationConfig()
    optimizer = create_optimizer(model, config, scene_extent=1.0)
    sum(parameter.sum() for parameter in model.parameters()).backward()
    optimizer.step()
    saved_means = model.means.detach().clone()
    saved_moments = optimizer.state[model.means]["exp_avg"].clone()
    saved_step = optimizer.state[model.means]["step"].clone()
    old_parameters = tuple(model.parameters())

    stats = DensityStatistics(model)
    stats.gradient_sum[:2] = 0.002
    stats.observations[:2] = 2
    stats.max_radii_px[3] = 21
    densify_and_prune(
        model,
        optimizer,
        stats,
        config,
        scene_extent=1.0,
        iteration=3100,
        generator=torch.Generator().manual_seed(0),
    )

    assert model.num_gaussians == 5
    assert all(parameter not in optimizer.state for parameter in old_parameters)
    torch.testing.assert_close(model.means[:3], saved_means[[0, 5, 0]])
    assert not torch.allclose(model.means[3:], saved_means[1].expand(2, -1))
    expected_split_scales = scales[1] * torch.exp(torch.tensor(-config.scaling_lr))
    torch.testing.assert_close(
        model.scales[3:], expected_split_scales.expand(2, 3) / 1.6
    )
    state = optimizer.state[model.means]
    torch.testing.assert_close(state["step"], saved_step)
    torch.testing.assert_close(state["exp_avg"][:2], saved_moments[[0, 5]])
    assert torch.count_nonzero(state["exp_avg"][2:]) == 0
    assert torch.count_nonzero(state["exp_avg_sq"][2:]) == 0
    for group in optimizer.param_groups:
        assert group["params"][0] is getattr(model, group["name"])

    before_reset = model.opacities.detach().clone()
    reset_opacity(model, optimizer)
    torch.testing.assert_close(model.opacities, before_reset.clamp_max(0.01))
    opacity_state = optimizer.state[model.opacity_logits]
    assert opacity_state["step"] == 1
    assert torch.count_nonzero(opacity_state["exp_avg"]) == 0
    assert torch.count_nonzero(opacity_state["exp_avg_sq"]) == 0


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
