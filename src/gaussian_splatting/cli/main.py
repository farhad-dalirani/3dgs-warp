import argparse
from collections.abc import Callable, Sequence

from gaussian_splatting.cli import inference, train, visualize_dataset

CommandHandler = Callable[[argparse.Namespace], int]


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI and register each command module."""
    parser = argparse.ArgumentParser(
        prog="gaussian-splatting",
        description="Train, run, and visualize 3D Gaussian Splatting models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    command_specs = (
        (
            "visualize-dataset",
            "Visualize COLMAP points, camera poses, and source images.",
            visualize_dataset.configure_parser,
        ),
        ("train", "Train a 3D Gaussian model.", train.configure_parser),
        (
            "inference",
            "Render with a trained 3D Gaussian model.",
            inference.configure_parser,
        ),
    )
    for name, help_text, configure_parser in command_specs:
        command_parser = subparsers.add_parser(
            name,
            help=help_text,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        configure_parser(command_parser)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and dispatch to the selected command module."""
    args = build_parser().parse_args(argv)
    handler: CommandHandler = args.handler
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
