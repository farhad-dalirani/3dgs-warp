import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from gaussian_splatting.config import DatasetConfig, VisualizerConfig
from gaussian_splatting.data import create_colmap_dataset
from gaussian_splatting.visualization import create_visualizer


def _optional_int(value: str) -> int | None:
    if value.lower() == "none":
        return None

    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive or 'none'")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _unit_float(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("value must be between 0 and 1")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    dataset_defaults = DatasetConfig(root_dir=Path("."))
    visualizer_defaults = VisualizerConfig()

    parser = argparse.ArgumentParser(
        prog="gaussian-splatting",
        description="Train, run, and visualize 3D Gaussian Splatting models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    visualize = subparsers.add_parser(
        "visualize-dataset",
        help="Visualize COLMAP points, camera poses, and source images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    visualize.add_argument(
        "dataset_root",
        type=Path,
        help="Dataset root containing images/ and sparse/0/.",
    )
    visualize.add_argument(
        "--images-dir",
        default=dataset_defaults.images_dir,
        help="Image directory, relative to the dataset root by default.",
    )
    visualize.add_argument(
        "--colmap-sparse-dir",
        default=dataset_defaults.colmap_sparse_dir,
        help="COLMAP sparse-model directory, relative to the dataset root.",
    )
    visualize.add_argument(
        "--output-dir",
        type=Path,
        default=visualizer_defaults.output_dir,
        help="Directory for saved Rerun .rrd recordings.",
    )
    visualize.add_argument(
        "--spawn",
        action=argparse.BooleanOptionalAction,
        default=visualizer_defaults.spawn,
        help="Open the live Rerun viewer.",
    )
    visualize.add_argument(
        "--save",
        action=argparse.BooleanOptionalAction,
        default=visualizer_defaults.save,
        help="Save a Rerun .rrd recording.",
    )
    visualize.add_argument(
        "--camera-images",
        action=argparse.BooleanOptionalAction,
        default=visualizer_defaults.visualize_camera_images,
        help="Show source images on camera frustums.",
    )
    visualize.add_argument(
        "--max-colmap-points",
        type=_optional_int,
        default=visualizer_defaults.max_colmap_points,
        metavar="COUNT|none",
        help="Maximum sparse points to show; use 'none' for every point.",
    )
    visualize.add_argument(
        "--point-radius",
        type=_positive_float,
        default=visualizer_defaults.colmap_point_radius,
        help="Radius of visualized sparse points.",
    )
    visualize.add_argument(
        "--max-image-size",
        type=_positive_int,
        default=visualizer_defaults.max_image_size,
        help="Maximum width or height of camera-plane thumbnails.",
    )
    visualize.add_argument(
        "--image-opacity",
        type=_unit_float,
        default=visualizer_defaults.image_opacity,
        help="Opacity of camera-plane images, between 0 and 1.",
    )
    visualize.set_defaults(handler=_visualize_dataset)

    train = subparsers.add_parser("train", help="Train a 3D Gaussian model.")
    train.set_defaults(handler=_not_implemented)

    inference = subparsers.add_parser(
        "inference",
        help="Render with a trained 3D Gaussian model.",
    )
    inference.set_defaults(handler=_not_implemented)
    return parser


def _visualize_dataset(args: argparse.Namespace) -> int:
    dataset = create_colmap_dataset(
        DatasetConfig(
            root_dir=args.dataset_root,
            images_dir=args.images_dir,
            colmap_sparse_dir=args.colmap_sparse_dir,
        )
    )
    visualizer = create_visualizer(
        VisualizerConfig(
            spawn=args.spawn,
            save=args.save,
            output_dir=args.output_dir,
            colmap_point_radius=args.point_radius,
            max_colmap_points=args.max_colmap_points,
            visualize_camera_images=args.camera_images,
            max_image_size=args.max_image_size,
            image_opacity=args.image_opacity,
        )
    )

    if dataset.points3D:
        xyz = np.array([point["xyz"] for point in dataset.points3D.values()])
        rgb = np.array([point["rgb"] for point in dataset.points3D.values()])
        visualizer.log_colmap_sparse_points(xyz=xyz, rgb=rgb)
    visualizer.log_colmap_camera_poses(
        cameras=dataset.cameras,
        images=dataset.images,
        image_paths=dataset.image_paths,
    )

    print(
        f"Visualized {len(dataset.points3D)} points and "
        f"{len(dataset.images)} cameras."
    )
    if visualizer.recording_path is not None:
        print(f"Recording: {visualizer.recording_path}")
    return 0


def _not_implemented(args: argparse.Namespace) -> int:
    print(f"The '{args.command}' command is not implemented yet.", file=sys.stderr)
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    """Run the 3D Gaussian Splatting command-line interface."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
