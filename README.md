# 3D Gaussian Splatting From Scratch

## Introduction

This repository provides a complete, from-scratch implementation of **3D Gaussian Splatting for Real-Time Radiance Field Rendering** [1].

The goal is to provide a clean, accessible, and extensible codebase for understanding, experimenting with, and building on 3D Gaussian Splatting.

- **Built entirely from scratch**: all major components are implemented without relying on an existing 3DGS codebase.
- **Fully configurable**: training, rendering, optimization, and model parameters can be easily customized.
- **Easy to modify and extend**: the codebase is structured with experimentation and research in mind.
- **Thoroughly documented**: implementations are accompanied by documentation to make the underlying ideas and algorithms easier to follow.
- **Interactive dataset visualization**: explore COLMAP point clouds, train/test camera poses, and source images in Viser.


## Quick Installation

0. Clone the repository and enter its directory

```bash
git clone https://github.com/farhad-dalirani/3D-Gaussian-Splatting-From-Scratch.git
cd 3D-Gaussian-Splatting-From-Scratch
```

1. Create a virtual environment

``` bash
make venv
```

2. Activate it

``` bash
source .venv/bin/activate
```

3. Install Dependencies and CUDA-Enabled PyTorch

``` bash
make install-gpu
make install-dev
```
If you want to change the version of cuda enabled torch (currently CUDA 12.8), you can modify install-gpu section in `Makefile`.

4. Verify GPU support

``` bash
make check-gpu
```

## How To Use

### Data
We use the [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) dataset [2], which contains several indoor and outdoor scenes. The dataset already includes the **COLMAP Structure-from-Motion (SfM)** reconstruction, including camera intrinsics, camera poses, and the sparse 3D point cloud, so no additional SfM preprocessing is required.

***Custom scenes*** are also supported, but they must be prepared in the same COLMAP-compatible format. At minimum, provide:

```text
scene/
├── images/
└── sparse/
    └── 0/
        ├── cameras.bin
        ├── images.bin
        └── points3D.bin
```

If you only have input images, run COLMAP [3] first to generate the required SfM reconstruction.

### Visualize a Dataset

Visualize an input dataset, including its sparse 3D point cloud, camera poses and frustums, source images, and train/test split:

```bash
gaussian-splatting visualize-dataset /path/to/scene
```

Open the localhost URL printed by the command in your browser. Orbit, pan, and zoom around the sparse point cloud, or click a camera frustum to jump to its pose. Blue frustums are training views and orange frustums are test views. The controls let you hide either split or the point cloud.

```bash
gaussian-splatting visualize-dataset --help
```

### Training

To train the 3D Gaussian Splatting model, execute a training command similar to the following. Run `gaussian-splatting train --help` to view the available command-line overrides for customizing training.

```bash
gaussian-splatting train /path/to/scene --output-path outputs/training/model.pt
```

After training, the 3D Gaussian Splatting model is saved to the specified output path. The saved model contains the learned 3D Gaussian positions, scales, rotations, opacities, and spherical harmonic color coefficients.

Checkpoints are saved every 1,000 steps and on graceful shutdown.

Morover, TensorBoard logs training metrics and evaluation results by default.

```bash
tensorboard --logdir outputs/training/tensorboard
```

To customize the evaluation interval, disable monitoring, or configure other settings, see `--help`.
See the [examples folder](examples/) for scripts that train models and open them in the viewer.


### Inference

Inference caches world-space covariance on the model device by default.
Pass `--no-cache-world-covariance` to recompute it each frame and release
that memory between frames.

Use inference to visualize trained 3D Gaussian models and render images from different viewpoints.

Open a trained model in the interactive Viser viewer:

```bash
gaussian-splatting inference outputs/training/model.pt /path/to/scene
```

Open the localhost URL printed by the command. The viewer centers a lossless PNG at its native size
with pixelated scaling. Use `--max-view-size 1237` to render with a 1237-pixel long edge. The other
dimension follows the starting scene camera's aspect ratio. Frames larger than the window are clipped. Use batch
inference below to save rendered images.

Render the held-out COLMAP cameras to PNG with the same model.

```bash
gaussian-splatting inference outputs/training/model.pt /path/to/scene \
  --split test --output-dir outputs/inference
```

Pass the same `--split-strategy` used during training to render the same
partition. For the random strategy, also match `--test-fraction`. Use
`--split train` or `--split all` to select other views. Each PNG is named
by its COLMAP image ID.

For all rendering options, and other configuration overrides, see:

```bash
gaussian-splatting inference --help
```

## Results

## License
Released under the MIT License. For used datasets, please check their respective licenses.

## References
```
- Kerbl, B., Kopanas, G., Leimkühler, T. and Drettakis, G., 2023. 3d gaussian splatting for real-time radiance field rendering. ACM Trans. Graph., 42(4), pp.139-1.
- Barron, J.T., Mildenhall, B., Verbin, D., Srinivasan, P.P. and Hedman, P., 2022, June. Mip-nerf 360: Unbounded anti-aliased neural radiance fields. In 2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) (pp. 5460-5469). IEEE.
- Schonberger, J.L. and Frahm, J.M., 2016. Structure-from-motion revisited. In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 4104-4113).
- Macklin, M. (2022) Warp: A High-performance Python Framework for GPU Simulation and Graphics [Software]. Available at: https://github.com/NVIDIA/warp.
```
