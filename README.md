# 3D Gaussian Splatting From Scratch

## Introduction

This repository provides a complete, from-scratch implementation of **3D Gaussian Splatting for Real-Time Radiance Field Rendering** [1].

The goal is to provide a clean, accessible, and extensible codebase for understanding, experimenting with, and building on 3D Gaussian Splatting.

- **Built entirely from scratch**: all major components are implemented without relying on an existing 3DGS codebase.
- **Fully configurable**: training, rendering, optimization, and model parameters can be easily customized.
- **Easy to modify and extend**: the codebase is structured with experimentation and research in mind.
- **Thoroughly documented**: implementations are accompanied by documentation to make the underlying ideas and algorithms easier to follow.
- **Interactive visualization**: visualize input datasets, monitor training and optimization step by step, and inspect rendered results in Rerun, including COLMAP point clouds, train/test camera views, and source images.


## Quick Installation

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

This opens the Rerun visualizer and saves a recording to the specified path (default: ./outputs/rerun/). See the config
classes for default values (src/gaussian_splatting/config) and run the following command for available options:

```bash
gaussian-splatting visualize-dataset --help
```

Saved visualizations can be opened again with Rerun:

```bash
rerun /path/to/rerun/saved/run/XXXX.rrd
```

Training-phase recordings will be viewable in the same way once training
visualization is implemented.


### Training

To train the 3D Gaussian Splatting model, execute a training command similar to the following. Run `gaussian-splatting train --help` to view the available command-line overrides for customizing training.

```bash
gaussian-splatting train /path/to/scene --output-path outputs/training/model.pt
```

After training, the 3D Gaussian Splatting model is saved to the specified output path. The saved model contains the learned 3D Gaussian positions, scales, rotations, opacities, and spherical harmonic color coefficients.


### Inference

## Results

## License
Released under the MIT License. For used datasets, please check their respective licenses.

## References
```
- Kerbl, B., Kopanas, G., Leimkühler, T. and Drettakis, G., 2023. 3d gaussian splatting for real-time radiance field rendering. ACM Trans. Graph., 42(4), pp.139-1.
- Barron, J.T., Mildenhall, B., Verbin, D., Srinivasan, P.P. and Hedman, P., 2022, June. Mip-nerf 360: Unbounded anti-aliased neural radiance fields. In 2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) (pp. 5460-5469). IEEE.
- Schonberger, J.L. and Frahm, J.M., 2016. Structure-from-motion revisited. In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 4104-4113).
```
