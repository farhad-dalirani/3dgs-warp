import argparse
import signal
from pathlib import Path
from types import FrameType

from gaussian_splatting.cli.arguments import (
    optional_positive_int,
    positive_float,
    positive_int,
    unit_float,
)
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
    optimization_defaults = OptimizationConfig()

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
        "--split-strategy",
        choices=("random", "graphdeco"),
        default=dataset_defaults.split_strategy,
        help="Hold out a seeded random subset or every eighth image by filename.",
    )
    parser.add_argument(
        "--test-fraction",
        type=unit_float,
        default=dataset_defaults.test_fraction,
        help="Fraction of views to hold out with the random strategy, in [0, 1).",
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
        help="Total training iterations.",
    )
    parser.add_argument(
        "--sparse-crop-training",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use sparse-crop updates after densification.",
    )
    parser.add_argument(
        "--crop-polish-steps",
        type=int,
        default=0,
        help="Final full-frame iterations with fresh optimizer moments in crop mode.",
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
        "--cache-decoded-images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cache decoded RGB images in host RAM as views are loaded.",
    )
    parser.add_argument(
        "--prefetch-gpu",
        action=argparse.BooleanOptionalAction,
        default=training_defaults.prefetch_gpu,
        help="Prefetch one training image ahead on CUDA.",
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
        help="Model output path. Training also exports a sibling PLY at the end.",
    )
    parser.add_argument(
        "--save-interval",
        type=optional_positive_int,
        default=training_defaults.save_interval,
        metavar="STEPS|none",
        help="Save after the first update and every N steps. Defaults to 'none'.",
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=training_defaults.show_progress,
        help="Show training progress and loss.",
    )
    logging = parser.add_argument_group("TensorBoard logging")
    logging.add_argument(
        "--tensorboard",
        action=argparse.BooleanOptionalAction,
        default=training_defaults.tensorboard,
        help="Log training metrics and evaluate held-out views.",
    )
    logging.add_argument(
        "--tensorboard-log-dir",
        type=Path,
        default=training_defaults.tensorboard_log_dir,
        help="TensorBoard runs directory. Defaults to tensorboard beside the model.",
    )
    logging.add_argument(
        "--log-interval",
        type=positive_int,
        default=training_defaults.log_interval,
        help="Steps between training scalar and progress updates.",
    )
    logging.add_argument(
        "--eval-interval",
        type=positive_int,
        default=training_defaults.eval_interval,
        help="Steps between held-out evaluations when TensorBoard is enabled.",
    )
    adam = parser.add_mutually_exclusive_group()
    adam.add_argument(
        "--selective-adam",
        action=argparse.BooleanOptionalAction,
        default=optimization_defaults.selective_adam,
        help="Update Adam parameters and moments for Gaussians with tile coverage.",
    )
    adam.add_argument(
        "--selective-adam-from-iter",
        type=positive_int,
        default=optimization_defaults.selective_adam_from_iter,
        help="Switch from dense Adam to Selective Adam at this iteration.",
    )
    density = parser.add_argument_group("adaptive density control")
    density.add_argument(
        "--adaptive-density",
        action=argparse.BooleanOptionalAction,
        default=optimization_defaults.adaptive_density,
        help="Clone, split, and prune Gaussians during training.",
    )
    density.add_argument(
        "--densify-from-iter",
        type=int,
        default=optimization_defaults.densify_from_iter,
        help="Densify only after this iteration.",
    )
    density.add_argument(
        "--densify-until-iter",
        type=positive_int,
        default=optimization_defaults.densify_until_iter,
        help="Stop density control at this iteration.",
    )
    density.add_argument(
        "--densification-interval",
        type=positive_int,
        default=optimization_defaults.densification_interval,
        help="Steps between density updates.",
    )
    density.add_argument(
        "--densify-grad-threshold",
        type=positive_float,
        default=optimization_defaults.densify_grad_threshold,
        help="Minimum average normalized screen-space gradient for densification.",
    )
    density.add_argument(
        "--percent-dense",
        type=positive_float,
        default=optimization_defaults.percent_dense,
        help="Scene extent fraction above which a Gaussian is split when densified.",
    )
    density.add_argument(
        "--opacity-reset-interval",
        type=positive_int,
        default=optimization_defaults.opacity_reset_interval,
        help="Steps between opacity resets.",
    )
    density.add_argument(
        "--screen-space-pruning",
        action=argparse.BooleanOptionalAction,
        default=optimization_defaults.screen_space_pruning,
        help=(
            "Prune Gaussians with an observed radius over 20 pixels "
            "after the first opacity reset."
        ),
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
        prefetch_gpu=args.prefetch_gpu,
        output_path=args.output_path,
        show_progress=args.progress,
        save_interval=args.save_interval,
        tensorboard=args.tensorboard,
        tensorboard_log_dir=args.tensorboard_log_dir,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        crop_polish_steps=args.crop_polish_steps if args.sparse_crop_training else None,
    )
    optimization_config = OptimizationConfig(
        adaptive_density=args.adaptive_density,
        selective_adam=args.selective_adam,
        selective_adam_from_iter=args.selective_adam_from_iter,
        densify_from_iter=args.densify_from_iter,
        densify_until_iter=args.densify_until_iter,
        densification_interval=args.densification_interval,
        densify_grad_threshold=args.densify_grad_threshold,
        percent_dense=args.percent_dense,
        opacity_reset_interval=args.opacity_reset_interval,
        screen_space_pruning=args.screen_space_pruning,
    )
    dataset = create_colmap_dataset(
        DatasetConfig(
            root_dir=args.dataset_root,
            images_dir=args.images_dir,
            colmap_sparse_dir=args.colmap_sparse_dir,
            test_fraction=args.test_fraction,
            split_strategy=args.split_strategy,
            cache_decoded_images=args.cache_decoded_images,
        )
    )
    model = create_gaussian_splatting_model(
        dataset.get_point_cloud(),
        GaussianSplattingModelConfig(
            device=args.device, max_sh_degree=args.max_sh_degree
        ),
    )
    stop_signal: int | None = None
    last_saved_step = 0

    def request_stop(signum: int, _frame: FrameType | None) -> None:
        nonlocal stop_signal
        if stop_signal is None:
            stop_signal = signum

    def save_if_due(step: int) -> None:
        nonlocal last_saved_step
        interval = config.save_interval
        if step == config.iterations or (
            interval is not None and (step == 1 or step % interval == 0)
        ):
            model.save(config.output_path)
            last_saved_step = step

    previous_handlers = {
        sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        if config.tensorboard:
            print(f"TensorBoard logs: {config.tensorboard_root}")
        completed = train(
            dataset,
            model,
            create_renderer(),
            config,
            optimization_config,
            should_stop=lambda: stop_signal is not None,
            on_iteration_end=save_if_due,
        )
        if completed > last_saved_step:
            model.save(config.output_path)
        if completed:
            ply_path = config.output_path.with_suffix(".ply")
            if ply_path == config.output_path:
                ply_path = config.output_path.with_name(
                    f"{config.output_path.name}.ply"
                )
            model.save_ply(ply_path)
            print(
                f"Saved {model.num_gaussians} Gaussians at step {completed} "
                f"to {config.output_path} and {ply_path}"
            )
        if stop_signal is not None:
            if not completed:
                print("Training stopped before completing an update.")
            return 128 + stop_signal
        return 0
    finally:
        for sig, previous_handler in previous_handlers.items():
            signal.signal(sig, previous_handler)
