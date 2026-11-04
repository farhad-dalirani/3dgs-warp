"""Preview the current renderer. Run with the project Python environment."""

from time import perf_counter

program_started = perf_counter()

from pathlib import Path
import sys

# Locate the repository when running this script from any directory.
PROJECT_ROOT = next(
    path for path in (Path(__file__).resolve().parent, *Path(__file__).resolve().parents)
    if (path / "src" / "gaussian_splatting").is_dir()
)
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import matplotlib.pyplot as plt
import torch
from dataclasses import replace

from gaussian_splatting.config import (
    DatasetConfig, GaussianSplattingModelConfig, RendererConfig,
)
from gaussian_splatting.data.camera import Camera
from gaussian_splatting.data.dataset import create_colmap_dataset
from gaussian_splatting.model.factory import create_gaussian_splatting_model
from gaussian_splatting.renderer.factory import create_renderer


DATASET_ROOT = "/home/study/Datasets/MipNeRF-360-dataset/360_v2/bicycle"  # e.g. PROJECT_ROOT / "datasets" / "garden"
VIEW_INDEX = 0
MAX_IMAGE_SIZE = 256  # Keep the Python rasterizer preview small.
DEVICE = "cuda"  # Change to "cuda" if both PyTorch and FAISS support CUDA.

reference_image = None
if DATASET_ROOT is None:
    # Camera looks along +Z. Three colored splats sit in front of it.
    positions = torch.tensor([
        [-0.6, -0.3, 3.0], [0.6, -0.3, 3.0], [0.0, 0.5, 3.5],
    ], dtype=torch.float32)
    colors = torch.tensor([
        [1.0, 0.15, 0.1], [0.1, 1.0, 0.2], [0.15, 0.3, 1.0],
    ], dtype=torch.float32)
    camera = Camera(
        width=128, height=128, fx=100.0, fy=100.0, cx=64.0, cy=64.0,
        rotation=torch.eye(3), translation=torch.zeros(3),
    )
    initial_opacity = 0.8
else:
    dataset = create_colmap_dataset(DatasetConfig(root_dir=Path(DATASET_ROOT)))
    sample = dataset[VIEW_INDEX]
    positions, colors = dataset.get_point_cloud()
    camera = sample.camera
    reference_image = sample.pixels
    initial_opacity = 0.1
    print(f"View: {sample.image_path.name}; sparse points: {len(positions):,}")

# Resize intrinsics together with the output dimensions.
scale = min(1.0, MAX_IMAGE_SIZE / max(camera.width, camera.height))
width = max(1, round(camera.width * scale))
height = max(1, round(camera.height * scale))
sx, sy = width / camera.width, height / camera.height
camera = replace(
    camera, width=width, height=height,
    fx=camera.fx * sx, fy=camera.fy * sy,
    cx=camera.cx * sx, cy=camera.cy * sy,
)

initialization_device = torch.device(DEVICE)
if initialization_device.type == "cuda":
    torch.cuda.synchronize(initialization_device)
initialization_started = perf_counter()
gaussian_model = create_gaussian_splatting_model(
    initial_pointcloud=(positions, colors),
    config=GaussianSplattingModelConfig(device=DEVICE, initial_opacity=initial_opacity),
)
if gaussian_model.device.type == "cuda":
    torch.cuda.synchronize(gaussian_model.device)
initialization_seconds = perf_counter() - initialization_started
print(f"3D Gaussian initialization: {initialization_seconds:.3f}s")
camera = camera.to(device=gaussian_model.device, dtype=gaussian_model.dtype)
renderer = create_renderer(RendererConfig(tile_size=16))
print(f"Gaussians: {gaussian_model.num_gaussians:,}; output: {width} x {height}")


# Calls projection, culling, tile coverage, depth sorting, and rasterization.
if gaussian_model.device.type == "cuda":
    torch.cuda.synchronize(gaussian_model.device)
render_started = perf_counter()
with torch.no_grad():
    rendered_image = renderer.render(camera=camera, gaussian_model=gaussian_model)
if gaussian_model.device.type == "cuda":
    torch.cuda.synchronize(gaussian_model.device)
render_seconds = perf_counter() - render_started

assert rendered_image.shape == (3, camera.height, camera.width)
assert torch.isfinite(rendered_image).all()
print(
    f"Rendering: {render_seconds:.3f}s ({render_seconds * 1000:.2f} ms); "
    f"shape: {tuple(rendered_image.shape)}"
)


preview = rendered_image.detach().cpu().permute(1, 2, 0).clamp(0, 1)
if reference_image is None:
    fig, ax = plt.subplots(figsize=(6, 6))
else:
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(reference_image.permute(1, 2, 0).cpu())
    axes[0].set_title("Reference")
    axes[0].axis("off")
    ax = axes[1]
ax.imshow(preview)
ax.set_title("Current renderer (untrained Gaussians)")
ax.axis("off")
plt.tight_layout()
print(f"Total before preview display: {perf_counter() - program_started:.3f}s")
plt.show()
print(
    f"Whole program (including preview window time): "
    f"{perf_counter() - program_started:.3f}s"
)
