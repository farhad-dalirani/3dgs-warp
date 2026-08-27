import argparse
from pathlib import Path

from gaussian_splatting.cli.arguments import (
    optional_positive_int,
    positive_float,
    positive_int,
    unit_float,
)
from gaussian_splatting.config import DatasetConfig, VisualizerConfig
from gaussian_splatting.data import create_colmap_dataset
from gaussian_splatting.visualization import create_visualizer


def configure_parser(parser: argparse.ArgumentParser) -> None:
    """Register arguments for the ``visualize-dataset`` command."""
    dataset_defaults = DatasetConfig(root_dir=Path("."))
    visualizer_defaults = VisualizerConfig()

    parser.add_argument(
        "dataset_root",
        type=Path,
        help="Dataset root containing images/ and sparse/0/.",
    )
    parser.add_argument(
        "--images-dir",
        default=dataset_defaults.images_dir,
        help="Image directory, relative to the dataset root by default.",
    )
    parser.add_argument(
        "--colmap-sparse-dir",
        default=dataset_defaults.colmap_sparse_dir,
        help="COLMAP sparse-model directory, relative to the dataset root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=visualizer_defaults.output_dir,
        help="Directory for saved Rerun .rrd recordings.",
    )
    parser.add_argument(
        "--spawn",
        action=argparse.BooleanOptionalAction,
        default=visualizer_defaults.spawn,
        help="Open the live Rerun viewer.",
    )
    parser.add_argument(
        "--save",
        action=argparse.BooleanOptionalAction,
        default=visualizer_defaults.save,
        help="Save a Rerun .rrd recording.",
    )
    parser.add_argument(
        "--camera-images",
        action=argparse.BooleanOptionalAction,
        default=visualizer_defaults.visualize_camera_images,
        help="Show source images on camera frustums.",
    )
    parser.add_argument(
        "--max-colmap-points",
        type=optional_positive_int,
        default=visualizer_defaults.max_colmap_points,
        metavar="COUNT|none",
        help="Maximum sparse points to show; use 'none' for every point.",
    )
    parser.add_argument(
        "--point-radius",
        type=positive_float,
        default=visualizer_defaults.colmap_point_radius,
        help="Radius of visualized sparse points.",
    )
    parser.add_argument(
        "--max-image-size",
        type=positive_int,
        default=visualizer_defaults.max_image_size,
        help="Maximum width or height of camera-plane thumbnails.",
    )
    parser.add_argument(
        "--image-opacity",
        type=unit_float,
        default=visualizer_defaults.image_opacity,
        help="Opacity of camera-plane images, between 0 and 1.",
    )
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    """Load and visualize a COLMAP dataset."""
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
    visualizer.log_dataset(dataset)

    print(
        f"Visualized {len(dataset.points3D)} points and {len(dataset.images)} cameras."
    )
    if visualizer.recording_path is not None:
        print(f"Recording: {visualizer.recording_path}")
    return 0
