import signal
import struct
from pathlib import Path

import pytest
import torch
from PIL import Image

from gaussian_splatting.cli.main import main
from gaussian_splatting.config import DatasetConfig, OptimizationConfig
from gaussian_splatting.data import create_colmap_dataset
from gaussian_splatting.data.camera import Camera
from gaussian_splatting.data.images import read_image
from gaussian_splatting.model import GaussianSplattingModel
from gaussian_splatting.renderer.factory import create_renderer
from gaussian_splatting.training.densification import (
    DensityStatistics,
    densify_and_prune,
)
from gaussian_splatting.training.losses import l1_dssim_loss, selected_tile_loss
from gaussian_splatting.training.optimization import create_optimizer
from gaussian_splatting.training.optimizer_state import reset_opacity
from gaussian_splatting.training.selective_adam import SelectiveAdam
from gaussian_splatting.training.tile_sampling import CropTileSampler


@pytest.fixture
def colmap_scene(tmp_path: Path) -> Path:
    """Write a two-view COLMAP scene for training command tests."""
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
    return tmp_path


@pytest.mark.parametrize(("enabled", "expected_reads"), [(True, 1), (False, 2)])
def test_decoded_image_cache(
    colmap_scene: Path,
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    expected_reads: int,
) -> None:
    reads = []

    def tracked_read(path: Path):
        reads.append(path)
        return read_image(path)

    monkeypatch.setattr("gaussian_splatting.data.dataset.read_image", tracked_read)
    dataset = create_colmap_dataset(
        DatasetConfig(colmap_scene, cache_decoded_images=enabled)
    )
    image_id = dataset.image_ids[0]
    first = dataset.get_by_image_id(image_id).pixels
    expected = first.clone()
    first.fill_(1)

    torch.testing.assert_close(dataset.get_by_image_id(image_id).pixels, expected)
    assert len(reads) == expected_reads


@pytest.mark.parametrize("adaptive_density", [False, True])
def test_training_cli_fits_and_saves_gaussians(
    colmap_scene: Path, adaptive_density: bool
) -> None:
    """Exercise COLMAP loading, scheduled splitting, and model I/O."""
    output_path = colmap_scene / "output" / "model.pt"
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
                str(colmap_scene),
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
                "--no-tensorboard",
                *density_args,
            ]
        )
        == 0
    )

    trained_model, _ = GaussianSplattingModel.load(output_path)
    assert output_path.with_suffix(".ply").is_file()
    assert trained_model.active_sh_degree == 1
    assert trained_model.num_gaussians == (4 if adaptive_density else 2)
    assert torch.count_nonzero(trained_model.sh_rest) > 0
    assert not (output_path.parent / "tensorboard").exists()

    if adaptive_density:
        return

    dataset = create_colmap_dataset(DatasetConfig(colmap_scene, test_fraction=0.0))
    initial_model = GaussianSplattingModel(dataset.get_point_cloud(), max_sh_degree=1)
    renderer = create_renderer()
    with torch.no_grad():
        for sample in dataset.iter_split("train"):
            initial = renderer.render(sample.camera, initial_model)
            trained = renderer.render(sample.camera, trained_model)
            assert l1_dssim_loss(sample.pixels, trained, 0.2) < l1_dssim_loss(
                sample.pixels, initial, 0.2
            )


@pytest.mark.parametrize("stop_signal", [signal.SIGINT, signal.SIGTERM])
def test_training_saves_latest_update_after_signal(
    colmap_scene: Path, stop_signal: signal.Signals, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Request a stop during rendering and verify the in-flight update is saved."""
    output_path = colmap_scene / "output" / "model.pt"
    renderer = create_renderer()
    render = renderer.render
    render_count = 0
    first_saved_means = None

    def render_and_interrupt(
        camera: Camera, model: GaussianSplattingModel
    ) -> torch.Tensor:
        nonlocal render_count, first_saved_means
        render_count += 1
        if render_count == 2:
            snapshot, _ = GaussianSplattingModel.load(output_path)
            first_saved_means = snapshot.means.detach()
            signal.raise_signal(stop_signal)
        return render(camera, model)

    monkeypatch.setattr(renderer, "render", render_and_interrupt)
    monkeypatch.setattr(
        "gaussian_splatting.cli.train.create_renderer", lambda: renderer
    )
    saved_handler = signal.getsignal(stop_signal)
    status = main(
        [
            "train",
            str(colmap_scene),
            "--device",
            "cpu",
            "--test-fraction",
            "0",
            "--iterations",
            "8",
            "--save-interval",
            "4",
            "--output-path",
            str(output_path),
            "--no-adaptive-density",
            "--no-progress",
            "--no-tensorboard",
        ]
    )
    assert status == 128 + stop_signal
    assert signal.getsignal(stop_signal) == saved_handler
    assert render_count == 2
    assert first_saved_means is not None
    model, _ = GaussianSplattingModel.load(output_path)
    assert not torch.equal(model.means, first_saved_means)


def test_training_writes_tensorboard_scalars(colmap_scene: Path) -> None:
    """Read actual event files and verify run tags and evaluation steps."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    output_path = colmap_scene / "output" / "model.pt"
    assert (
        main(
            [
                "train",
                str(colmap_scene),
                "--device",
                "cpu",
                "--iterations",
                "3",
                "--eval-interval",
                "2",
                "--log-interval",
                "1",
                "--save-interval",
                "none",
                "--output-path",
                str(output_path),
                "--no-progress",
            ]
        )
        == 0
    )
    (run_dir,) = (output_path.parent / "tensorboard").iterdir()
    events = EventAccumulator(str(run_dir)).Reload()
    tags = events.Tags()["scalars"]
    assert set(tags) >= {
        "train/loss",
        "train/image_downscale",
        "test/loss",
        "test/psnr",
        "test/ssim",
        "learning_rate/means",
        "learning_rate/opacity_logits",
        "model/gaussians",
        "model/sh_degree",
    }
    assert [event.step for event in events.Scalars("train/loss")] == [1, 2, 3]
    assert [event.step for event in events.Scalars("test/loss")] == [2, 3]
    assert events.Scalars("test/psnr")[-1].value > 0.0
    assert -1.0 <= events.Scalars("test/ssim")[-1].value <= 1.0


def test_inference_renders_held_out_colmap_view(colmap_scene: Path) -> None:
    """Load a model artifact and render only the deterministic held-out view."""
    dataset = create_colmap_dataset(DatasetConfig(colmap_scene))
    model = GaussianSplattingModel(dataset.get_point_cloud())
    model_path = colmap_scene / "model.pt"
    model.save(model_path)
    output_dir = colmap_scene / "rendered"

    assert (
        main(
            [
                "inference",
                str(model_path),
                str(colmap_scene),
                "--device",
                "cpu",
                "--split",
                "test",
                "--image-downscale",
                "2",
                "--output-dir",
                str(output_dir),
            ]
        )
        == 0
    )
    (image_id,) = dataset.test_image_ids
    (rendered_path,) = output_dir.glob("*.png")
    assert rendered_path.name == f"{image_id:06d}.png"
    with Image.open(rendered_path) as image:
        assert image.mode == "RGB"
        assert image.size == (10, 8)
        assert image.getbbox() is not None


@pytest.mark.parametrize("screen_space_pruning", [True, False])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@pytest.mark.parametrize("selective", [False, True])
def test_density_control_remaps_adam_rows_and_resets_opacity(
    screen_space_pruning: bool,
    device: str,
    selective: bool,
) -> None:
    """Exercise cloning, splitting, opacity and size pruning, and Adam state."""
    means = torch.arange(18, dtype=torch.float32, device=device).reshape(6, 3)
    scales = torch.tensor([0.005, 0.08, 0.005, 0.005, 0.15, 0.005], device=device)
    opacities = torch.tensor([0.1, 0.1, 0.002, 0.1, 0.1, 0.007], device=device)
    model = GaussianSplattingModel.from_parameter_state(
        {
            "means": means,
            "log_scales": scales.log()[:, None].expand(-1, 3).contiguous(),
            "opacity_logits": opacities.logit()[:, None],
            "quaternions": torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).repeat(
                6, 1
            ),
            "sh_dc": torch.ones((6, 1, 3), device=device),
            "sh_rest": torch.zeros((6, 0, 3), device=device),
        }
    )
    config = OptimizationConfig(
        screen_space_pruning=screen_space_pruning, selective_adam=selective
    )
    optimizer = create_optimizer(model, config, scene_extent=1.0)
    assert optimizer.defaults["fused"] is (
        True if device == "cuda" and not selective else None
    )
    sum(parameter.sum() for parameter in model.parameters()).backward()
    if selective:
        optimizer.step(visible_ids=torch.arange(6, device=device))
    else:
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
        generator=torch.Generator(device=device).manual_seed(0),
    )

    retained_ids = [0, 5] if screen_space_pruning else [0, 3, 5]
    retained_count = len(retained_ids)
    split_start = retained_count + 1
    assert model.num_gaussians == split_start + 2
    assert all(parameter not in optimizer.state for parameter in old_parameters)
    torch.testing.assert_close(
        model.means[:split_start], saved_means[retained_ids + [0]]
    )
    assert not torch.allclose(model.means[split_start:], saved_means[1].expand(2, -1))
    expected_split_scales = scales[1] * torch.exp(scales.new_tensor(-config.scaling_lr))
    torch.testing.assert_close(
        model.scales[split_start:], expected_split_scales.expand(2, 3) / 1.6
    )
    state = optimizer.state[model.means]
    torch.testing.assert_close(state["step"], saved_step)
    torch.testing.assert_close(
        state["exp_avg"][:retained_count], saved_moments[retained_ids]
    )
    assert torch.count_nonzero(state["exp_avg"][retained_count:]) == 0
    assert torch.count_nonzero(state["exp_avg_sq"][retained_count:]) == 0
    for group in optimizer.param_groups:
        assert group["params"][0] is getattr(model, group["name"])

    before_reset = model.opacities.detach().clone()
    reset_opacity(model, optimizer)
    torch.testing.assert_close(model.opacities, before_reset.clamp_max(0.01))
    opacity_state = optimizer.state[model.opacity_logits]
    assert opacity_state["step"] == 1
    assert torch.count_nonzero(opacity_state["exp_avg"]) == 0
    assert torch.count_nonzero(opacity_state["exp_avg_sq"]) == 0

    optimizer.zero_grad(set_to_none=True)
    sum(parameter.sum() for parameter in model.parameters()).backward()
    if selective:
        optimizer.step(visible_ids=torch.arange(model.num_gaussians, device=device))
    else:
        optimizer.step()
    for parameter in model.parameters():
        if selective and parameter.numel() == 0:
            assert parameter not in optimizer.state
        else:
            assert optimizer.state[parameter]["step"] == 2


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


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_selective_adam_skips_invisible_momentum(device: str) -> None:
    """Match Adam for visible rows and freeze invisible rows with existing momentum."""
    parameter = torch.nn.Parameter(torch.ones((2, 3), device=device))
    reference = torch.nn.Parameter(parameter.detach().clone())
    optimizer = SelectiveAdam([parameter])
    dense = torch.optim.Adam([reference])
    for ids in ([0, 1], [1]):
        parameter.grad = torch.full_like(parameter, 2.5)
        reference.grad = torch.zeros_like(reference)
        reference.grad[ids] = parameter.grad[ids]
        optimizer.step(visible_ids=torch.tensor(ids, device=device))
        dense.step()
        torch.testing.assert_close(parameter[ids], reference[ids])
        if len(ids) == 2:
            old_row = parameter[0].detach().clone()
            old_moments = [
                optimizer.state[parameter][key][0].clone()
                for key in ("exp_avg", "exp_avg_sq")
            ]
    torch.testing.assert_close(parameter[0], old_row, rtol=0, atol=0)
    for key, previous in zip(("exp_avg", "exp_avg_sq"), old_moments, strict=True):
        torch.testing.assert_close(
            optimizer.state[parameter][key][0], previous, rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_adam_switch_reuses_moments_and_continues_bias_correction(device: str) -> None:
    """The switch keeps moments and matches Adam when all rows remain visible."""
    parameter = torch.nn.Parameter(torch.ones((2, 3), device=device))
    reference = torch.nn.Parameter(parameter.detach().clone())
    adam = torch.optim.Adam([parameter], fused=device == "cuda")
    dense = torch.optim.Adam([reference], fused=device == "cuda")
    for opt, param in ((adam, parameter), (dense, reference)):
        param.grad = torch.full_like(param, 2.5)
        opt.step()
    selective = SelectiveAdam.from_adam(adam)
    state = selective.state[parameter]
    assert state["step"].device.type == "cpu"
    assert state["step"].item() == 1
    for key in ("exp_avg", "exp_avg_sq"):
        assert state[key] is adam.state[parameter][key]
    selective.step(visible_ids=torch.arange(2, device=device))
    dense.step()
    torch.testing.assert_close(parameter, reference)
    assert state["step"].item() == 2


def test_crop_loss_partitions_full_frame_loss_and_gradient() -> None:
    """Crop cores partition the frame and their halos preserve SSIM context."""
    width, height, tile_size = 19, 23, 4
    camera = Camera(width, height, 20, 20, 9, 11, torch.eye(3), torch.zeros(3))
    sampler = CropTileSampler(grid=2, seed=0)
    generator = torch.Generator().manual_seed(0)
    target = torch.rand(3, height, width, generator=generator, dtype=torch.float64)
    prediction = torch.rand(
        target.shape, generator=generator, dtype=target.dtype, requires_grad=True
    )
    coverage = torch.zeros((height, width), dtype=torch.int32)
    weighted_losses = []
    for _ in range(4):
        (left, top, right, bottom), core = sampler.choose(camera, 1, tile_size)
        pixels = core.repeat_interleave(tile_size, 0).repeat_interleave(tile_size, 1)
        pixels = pixels[: bottom - top, : right - left]
        coverage[top:bottom, left:right] += pixels
        loss = selected_tile_loss(
            target[:, top:bottom, left:right],
            prediction[:, top:bottom, left:right],
            core,
            tile_size,
            0.2,
        )
        weighted_losses.append(loss * pixels.sum())

    torch.testing.assert_close(coverage, torch.ones_like(coverage))
    cropped_loss = torch.stack(weighted_losses).sum() / (height * width)
    full_loss = l1_dssim_loss(target, prediction, 0.2)
    torch.testing.assert_close(cropped_loss, full_loss)
    torch.testing.assert_close(
        torch.autograd.grad(cropped_loss, prediction)[0],
        torch.autograd.grad(full_loss, prediction)[0],
    )
