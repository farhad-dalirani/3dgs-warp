"""Run the current renderer pipeline on Gaussians initialized from COLMAP."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from gaussian_splatting.config import DatasetConfig, GaussianSplattingModelConfig
from gaussian_splatting.data import create_colmap_dataset
from gaussian_splatting.model import create_gaussian_splatting_model
from gaussian_splatting.renderer.factory import create_renderer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the implemented renderer stages on a COLMAP scene."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/home/home/Downloads/360_v2/bicycle"),
        help="Dataset directory containing images/ and sparse/0/.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Position in the dataset's sorted COLMAP image-ID sequence.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Device used to initialize and process the Gaussians.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = create_colmap_dataset(DatasetConfig(root_dir=args.dataset_root))

    if not 0 <= args.camera_index < len(dataset.image_ids):
        raise ValueError(
            f"camera-index must lie in [0, {len(dataset.image_ids)}), "
            f"received {args.camera_index}"
        )

    model = create_gaussian_splatting_model(
        dataset.get_point_cloud(),
        GaussianSplattingModelConfig(device=args.device),
    )
    image_id = dataset.image_ids[args.camera_index]
    camera = dataset.get_camera(image_id)
    camera = replace(
        camera,
        rotation=camera.rotation.to(model.device),
        translation=camera.translation.to(model.device),
    )
    renderer = create_renderer()

    print(f"Dataset: {args.dataset_root}")
    print(f"Initial Gaussians: {model.num_gaussians:,}")
    print(f"COLMAP image ID: {image_id}")
    print(f"Camera resolution: {camera.width} x {camera.height}")
    print(f"Device: {model.device}")

    with torch.no_grad():
        renderer.render(camera=camera, gaussian_model=model)

    print("Current renderer stages completed successfully.")


if __name__ == "__main__":
    main()
