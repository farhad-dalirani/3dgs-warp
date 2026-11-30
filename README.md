# 3D Gaussian Splatting from Scratch with NVIDIA Warp

## Introduction

This repository provides a complete, from-scratch implementation of **3D Gaussian Splatting for Real-Time Radiance Field Rendering** [1].

The goal of **3DGS Warp** is to provide a clean, accessible, and extensible codebase for understanding, experimenting with, and building on 3D Gaussian Splatting.

- **Built entirely from scratch**: all major components are implemented without relying on an existing 3DGS codebase.
- **Fully configurable**: training, rendering, optimization, and model parameters can be easily customized.
- **Easy to modify and extend**: the codebase is structured with experimentation and research in mind.
- **Thoroughly documented**: implementations are accompanied by documentation to make the underlying ideas and algorithms easier to follow.
- **Interactive visualization and inference** in Viser for exploring sparse point clouds, training and test camera poses, and source images, and viewing trained models from new viewpoints.

---

## Quick Installation

0. Clone the repository and enter its directory

```bash
git clone https://github.com/farhad-dalirani/3dgs-warp.git
cd 3dgs-warp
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

---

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

Activate the virtual environment before running the commands below.

```bash
source .venv/bin/activate
```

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

To train the 3D Gaussian Splatting model, execute a training command similar to the following.

```bash
gaussian-splatting train /path/to/scene --output-path outputs/training/model.pt
```

After training, the 3D Gaussian Splatting model is saved to the specified output path. The saved model contains the learned 3D Gaussian positions, scales, rotations, opacities, and spherical harmonic color coefficients.

Training saves the model. It also exports a Gaussian Splat PLY (for example, `model.ply` beside `model.pt`) for compatible viewers and editors.

TensorBoard logs training metrics by default. Held-out evaluation runs every N steps and at the final step. Set N with `--eval-interval`, which defaults to 1,000.

```bash
tensorboard --logdir outputs/training/tensorboard
```

Run `gaussian-splatting train --help` for options such as switching to
Selective Adam optimizer, changing the evaluation interval, disabling monitoring,
and configuring other training settings, hyperparameters, and algorithms.

See the [examples folder](examples/) for scripts that train models and open
them in the viewer.


### Inference

Use inference to visualize trained 3D Gaussian models and render images from different viewpoints.

Open a trained 3DGS model in the interactive Viser viewer:

```bash
gaussian-splatting inference outputs/training/model.pt /path/to/scene
```

Open the localhost URL printed by the command. The viewer streams lossless raw RGB
frames and displays them at their native size. A 1920 × 1080 frame uses 6.22 MB
of local loopback traffic. The longest edge defaults to 1280 pixels and can be set with
`--max-view-size`. The other dimension follows the starting scene camera's aspect ratio.
Frames larger than the window are clipped.

Also, you can render the held-out COLMAP cameras to PNG with the same model.

```bash
gaussian-splatting inference outputs/training/model.pt /path/to/scene \
  --split test --output-dir outputs/inference
```

For all rendering options, and other configuration overrides, see:

```bash
gaussian-splatting inference --help
```

See the [examples folder](examples/) for interactive and batch inference commands.

To view or edit the trained scene in another tool, import the exported `model.ply`
into a Gaussian Splat editor such as SuperSplat.

---

## Results

---

## License
Released under the MIT License. For used datasets, please check their respective licenses.

---

## Citation

If you use this software in your work and would like to cite it, please use the following BibTeX entry.

```bibtex
@misc{dalirani2026_3dgs_warp,
  author       = {Dalirani, Farhad},
  title        = {{3D Gaussian Splatting from Scratch with NVIDIA Warp}},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/farhad-dalirani/3dgs-warp}
}
```

---

## References
```
- Kerbl, B., Kopanas, G., Leimkühler, T. and Drettakis, G., 2023. 3d gaussian splatting for real-time radiance field rendering. ACM Trans. Graph., 42(4), pp.139-1.
- Barron, J.T., Mildenhall, B., Verbin, D., Srinivasan, P.P. and Hedman, P., 2022, June. Mip-nerf 360: Unbounded anti-aliased neural radiance fields. In 2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) (pp. 5460-5469). IEEE.
- Schonberger, J.L. and Frahm, J.M., 2016. Structure-from-motion revisited. In Proceedings of the IEEE conference on computer vision and pattern recognition (pp. 4104-4113).
- Macklin, M. (2022) Warp: A High-performance Python Framework for GPU Simulation and Graphics [Software]. Available at: https://github.com/NVIDIA/warp.
```
