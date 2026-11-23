import argparse
from pathlib import Path

from gaussian_splatting.cli.arguments import positive_int, unit_float
from gaussian_splatting.config import (
    DatasetConfig,
    GaussianSplattingModelConfig,
    OptimizationConfig,
    TrainingConfig,
)
from gaussian_splatting.data import create_colmap_dataset
from gaussian_splatting.model.factory import create_gaussian_splatting_model
from gaussian_splatting.model.spherical_harmonics import MAX_SH_DEGREE
from gaussian_splatting.renderer.factory import create_renderer
from gaussian_splatting.training.trainer import train


def configure_parser(parser: argparse.ArgumentParser) -> None:
    """Register arguments for the train command."""
    dataset_defaults = DatasetConfig(root_dir=Path("."))
    model_defaults = GaussianSplattingModelConfig()
    training_defaults = TrainingConfig()

    parser.add_argument("dataset_root", type=Path, help="Root of the COLMAP scene.")
    parser.add_argument(
        "--images-dir",
        default=dataset_defaults.images_dir,
        help="Source image directory.",
    )
    parser.add_argument(
        "--colmap-sparse-dir",
        default=dataset_defaults.colmap_sparse_dir,
        help="COLMAP sparse-model directory.",
    )
    parser.add_argument(
        "--test-fraction",
        type=unit_float,
        default=dataset_defaults.test_fraction,
        help="Fraction of views to hold out, in [0, 1).",
    )
    parser.add_argument(
        "--device", default=model_defaults.device, help="PyTorch device or auto."
    )
    parser.add_argument(
        "--max-sh-degree",
        type=int,
        choices=range(MAX_SH_DEGREE + 1),
        default=model_defaults.max_sh_degree,
        help="Highest spherical-harmonic degree to fit.",
    )
    parser.add_argument(
        "--iterations",
        type=positive_int,
        default=training_defaults.iterations,
        help="Number of Adam updates.",
    )
    parser.add_argument(
        "--seed", type=int, default=training_defaults.seed, help="Camera shuffle seed."
    )
    parser.add_argument(
        "--sh-degree-interval",
        type=positive_int,
        default=training_defaults.sh_degree_interval,
        help="Number of steps between spherical-harmonic band activations.",
    )
    parser.add_argument(
        "--image-downscale",
        type=positive_int,
        default=training_defaults.image_downscale,
        help="Divide source image dimensions by this factor for the base resolution.",
    )
    parser.add_argument(
        "--resolution-warmup-steps",
        type=positive_int,
        nargs="*",
        default=training_defaults.resolution_warmup_steps,
        help="Steps after which resolution doubles. Pass without values to disable.",
    )
    parser.add_argument(
        "--lambda-dssim",
        type=unit_float,
        default=training_defaults.lambda_dssim,
        help="Weight of the D-SSIM loss term.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=training_defaults.output_path,
        help="Path for the trained model artifact.",
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=training_defaults.show_progress,
        help="Show training progress and loss.",
    )
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    """Fit a model from COLMAP points and save the trained parameters."""
    config = TrainingConfig(
        iterations=args.iterations,
        seed=args.seed,
        lambda_dssim=args.lambda_dssim,
        sh_degree_interval=args.sh_degree_interval,
        image_downscale=args.image_downscale,
        resolution_warmup_steps=tuple(args.resolution_warmup_steps),
        output_path=args.output_path,
        show_progress=args.progress,
    )
    dataset = create_colmap_dataset(
        DatasetConfig(
            root_dir=args.dataset_root,
            images_dir=args.images_dir,
            colmap_sparse_dir=args.colmap_sparse_dir,
            test_fraction=args.test_fraction,
        )
    )
    model = create_gaussian_splatting_model(
        dataset.get_point_cloud(),
        GaussianSplattingModelConfig(
            device=args.device, max_sh_degree=args.max_sh_degree
        ),
    )
    train(dataset, model, create_renderer(), config, OptimizationConfig())
    model.save(config.output_path)
    print(f"Saved {model.num_gaussians} Gaussians to {config.output_path}")
    return 0
