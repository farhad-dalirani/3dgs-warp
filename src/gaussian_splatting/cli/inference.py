import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from gaussian_splatting.cli.arguments import positive_int, unit_float
from gaussian_splatting.config import (
    DatasetConfig,
    GaussianSplattingModelConfig,
    RendererConfig,
)
from gaussian_splatting.data import create_colmap_dataset
from gaussian_splatting.data.images import downscaled_image_size
from gaussian_splatting.inference import render_rgb
from gaussian_splatting.model import GaussianSplattingModel
from gaussian_splatting.renderer.factory import create_renderer
from gaussian_splatting.visualization.inference_viewer import serve_inference


def configure_parser(parser: argparse.ArgumentParser) -> None:
    """Register arguments for the inference command."""
    defaults = DatasetConfig(root_dir=Path("."))
    parser.add_argument("model_path", type=Path, help="Saved Gaussian model (.pt).")
    parser.add_argument(
        "dataset_root",
        type=Path,
        nargs="?",
        help="COLMAP scene for camera poses. Optional if the live model has a camera.",
    )
    parser.add_argument("--device", default=GaussianSplattingModelConfig().device)
    parser.add_argument("--images-dir", default=defaults.images_dir)
    parser.add_argument("--colmap-sparse-dir", default=defaults.colmap_sparse_dir)
    parser.add_argument(
        "--split-strategy",
        choices=("random", "graphdeco"),
        default=defaults.split_strategy,
        help="Hold out a seeded random subset or every eighth image by filename.",
    )
    parser.add_argument(
        "--test-fraction",
        type=unit_float,
        default=defaults.test_fraction,
        help="Fraction of views to hold out with the random strategy, in [0, 1).",
    )
    parser.add_argument(
        "--cache-world-covariance",
        action=argparse.BooleanOptionalAction,
        default=RendererConfig().cache_world_covariance,
        help="Cache world-space covariance between frames (enabled by default).",
    )
    viewer = parser.add_argument_group("interactive viewer (default)")
    viewer.add_argument(
        "--port",
        type=positive_int,
        default=8080,
        help="Preferred localhost port.",
    )
    viewer.add_argument(
        "--max-view-size",
        type=positive_int,
        default=1280,
        help="Longest edge of the live render in pixels (default: 1280).",
    )
    batch = parser.add_argument_group("batch rendering")
    batch.add_argument(
        "--split",
        choices=("train", "test", "all"),
        help="Render the selected COLMAP views to PNG instead of serving a viewer.",
    )
    batch.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/inference"),
        help="Destination directory for rendered PNGs.",
    )
    batch.add_argument(
        "--image-downscale",
        type=positive_int,
        default=1,
        help="Divide registered image dimensions by this factor for batch rendering.",
    )
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    """Load a trained model and run interactive or batch inference."""
    if args.split is not None and args.dataset_root is None:
        print("Batch inference requires a COLMAP dataset root.", file=sys.stderr)
        return 2

    model, camera = GaussianSplattingModel.load(args.model_path, device=args.device)
    model.eval()
    renderer = create_renderer()
    dataset = None
    if args.dataset_root is not None:
        dataset = create_colmap_dataset(
            DatasetConfig(
                root_dir=args.dataset_root,
                images_dir=args.images_dir,
                colmap_sparse_dir=args.colmap_sparse_dir,
                test_fraction=args.test_fraction,
                split_strategy=args.split_strategy,
            )
        )

    world_covariances = None
    if args.cache_world_covariance:
        with torch.no_grad():
            world_covariances = model.compute_covariances_w(
                validate_values=not model.means_w.is_cuda
            )

    if args.split is None:
        if dataset is not None and dataset.image_ids:
            camera = dataset.get_camera(dataset.image_ids[0])
        if camera is None:
            print(
                "Provide a COLMAP dataset root to choose a starting camera.",
                file=sys.stderr,
            )
            return 2
        serve_inference(
            model,
            renderer,
            camera,
            args.port,
            args.max_view_size,
            world_covariances=world_covariances,
        )
        return 0

    assert dataset is not None
    image_ids = (
        dataset.image_ids
        if args.split == "all"
        else dataset.get_split_image_ids(args.split)
    )
    if not image_ids:
        print(
            f"The {args.split} split contains no registered cameras.", file=sys.stderr
        )
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for image_id in tqdm(image_ids, desc="Rendering", unit="view"):
        camera = dataset.get_camera(image_id)
        if args.image_downscale != 1:
            camera = camera.resized(
                *downscaled_image_size(
                    camera.width, camera.height, args.image_downscale
                ),
            )
        image = render_rgb(model, renderer, camera, world_covariances=world_covariances)
        Image.fromarray(image).save(args.output_dir / f"{image_id:06d}.png")

    print(f"Saved {len(image_ids)} renders to {args.output_dir}")
    return 0
