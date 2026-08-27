import argparse
import sys


def configure_parser(parser: argparse.ArgumentParser) -> None:
    """Register arguments for the ``train`` command."""
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    """Run training once the training pipeline is implemented."""
    print(f"The '{args.command}' command is not implemented yet.", file=sys.stderr)
    return 2
