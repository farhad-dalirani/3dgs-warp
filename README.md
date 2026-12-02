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
Selective Adam optimizer, enabling sparse tile-based training, changing the evaluation interval, disabling monitoring,
and configuring other training settings, hyperparameters, and algorithms.

The [sparse-crop examples](examples/sparse_crop/) and [full-frame examples](examples/full_frame/)
train the nine benchmark scenes, open the viewer, and export held-out renders.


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

Both Mip-NeRF 360 benchmarks ran on a single NVIDIA GeForce RTX 5090. The [sparse-crop examples](examples/sparse_crop/) and [full-frame examples](examples/full_frame/) show the settings for each benchmark. Indoor scenes use half-resolution images and outdoor scenes use quarter-resolution images, matching the [original 3D Gaussian Splatting benchmark script](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/full_eval.py#L480-L489). The Graphdeco split holds out every eighth image in filename order.

### Sparse-crop training

The example scripts use 25,500 iterations per scene, including 500 final
full-frame polish iterations. This benchmark used the same RTX 5090, source
image scales, Graphdeco held-out views, and wall-clock timing scope as the
full-frame benchmark. The average weights each scene equally.

| Scene | Source image scale | Training time (s) | Final Gaussians | PSNR (dB) ↑ | SSIM ↑ | Reconstruction loss ↓ |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| Bicycle | 1/4 | 447.26 | 4,917,756 | 25.038 | 0.754294 | 0.080642 |
| Bonsai | 1/2 | 394.54 | 1,135,216 | 31.408 | 0.938790 | 0.025126 |
| Counter | 1/2 | 425.12 | 1,009,888 | 28.598 | 0.903467 | 0.034751 |
| Flowers | 1/4 | 371.53 | 2,899,701 | 21.582 | 0.602939 | 0.124791 |
| Garden | 1/4 | 393.97 | 3,748,532 | 26.995 | 0.847399 | 0.053859 |
| Kitchen | 1/2 | 488.64 | 1,476,021 | 30.898 | 0.923853 | 0.029694 |
| Room | 1/2 | 414.49 | 1,282,045 | 30.994 | 0.913973 | 0.030976 |
| Stump | 1/4 | 387.86 | 4,373,605 | 26.603 | 0.768827 | 0.072283 |
| Treehill | 1/4 | 363.04 | 3,110,686 | 22.480 | 0.628442 | 0.112058 |
| **Average** | — | **409.61** | **2,661,494** | **27.177** | **0.809109** | **0.062687** |
| **Original 3DGS paper average (30,000 iterations)** | — | 2,493 | — | 27.21 | 0.815 | — |

Compared with the 30,000-iteration full-frame benchmark, this schedule reduced
average training time from 786.63 s to 409.61 s (47.9%). Average held-out PSNR
fell by 0.233 dB, and average SSIM fell by 0.003754.

### Full-frame training (without sparse crops)

The full-frame benchmark uses 30,000 iterations per scene. Training time is the wall-clock duration of the CLI command, including dataset loading, evaluation after every 1,000 training iterations, and model and PLY export. PSNR, SSIM, and reconstruction loss are averaged over held-out views at step 30,000. The average weights each scene equally.

| Scene | Image scale | Training time (s) | Final Gaussians | PSNR (dB) ↑ | SSIM ↑ | Reconstruction loss ↓ |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| Bicycle | 1/4 | 884.0 | 5,980,905 | 25.05 | 0.7565 | 0.07997 |
| Bonsai | 1/2 | 699.0 | 1,280,563 | 32.17 | 0.9427 | 0.02321 |
| Counter | 1/2 | 795.4 | 1,222,318 | 29.03 | 0.9095 | 0.03268 |
| Flowers | 1/4 | 669.7 | 3,606,979 | 21.48 | 0.6022 | 0.12479 |
| Garden | 1/4 | 938.4 | 5,690,138 | 27.34 | 0.8630 | 0.04939 |
| Kitchen | 1/2 | 1,032.2 | 1,880,709 | 31.37 | 0.9286 | 0.02775 |
| Room | 1/2 | 782.5 | 1,588,109 | 31.45 | 0.9208 | 0.02879 |
| Stump | 1/4 | 633.9 | 4,829,683 | 26.36 | 0.7622 | 0.07436 |
| Treehill | 1/4 | 644.7 | 3,669,656 | 22.44 | 0.6302 | 0.11158 |
| **3DGS Warp Average** | — | **786.6** | 3,305,451 | **27.41** | 0.8129 | 0.06139 |
| **Original 3DGS paper average (30,000 iterations)** | — | 2,493 | — | 27.21 | **0.815** | — |

In the original paper *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, Kerbl et al. (2023) report an average training time of 41 min 33 s per scene on an NVIDIA RTX A6000. The 3dgs-warp runs used an NVIDIA GeForce RTX 5090.

### Inference FPS

Inference uses the same 30,000-iteration checkpoints on an NVIDIA GeForce RTX
5090. Each measurement covers three passes over the held-out views after three
warm-up frames. Timing includes rendering with cached world covariances and RGB
readback to the CPU. PNG export and browser display are outside the timed region.
The average weights each scene equally.

| Scene | 720p (1280 × 720) FPS | Full HD (1920 × 1080) FPS | Original resolution | Original FPS |
| --- | ---: | ---: | ---: | ---: |
| Bicycle | 126.4 | 98.8 | 4946 × 3286 | 21.3 |
| Bonsai | 284.4 | 184.0 | 3118 × 2078 | 78.0 |
| Counter | 252.3 | 173.3 | 3115 × 2076 | 77.5 |
| Flowers | 204.6 | 151.1 | 5025 × 3312 | 34.9 |
| Garden | 121.3 | 101.3 | 5187 × 3361 | 30.2 |
| Kitchen | 172.9 | 125.9 | 3115 × 2078 | 61.1 |
| Room | 252.7 | 172.5 | 3114 × 2075 | 76.4 |
| Stump | 183.1 | 136.2 | 4978 × 3300 | 23.7 |
| Treehill | 195.1 | 142.9 | 5068 × 3326 | 22.4 |
| **Average** | **199.2** | **142.9** | — | **47.3** |

---

## What changed from the original 3DGS paper?

- **Warp renderer.** We implement the original tile-sorted alpha compositing and its backward pass in NVIDIA Warp. Where practical, we replace PyTorch operations with custom Warp kernels and fuse operations to reduce kernel launches and memory traffic. The renderer also uses fused projection and GPU radix sorting. [1, 4]
- **Tile culling.** Before sorting, we skip Gaussian–tile pairs whose maximum alpha is below the cutoff. This uses the same culling idea as StopThePop, with a conservative numerical margin. [5]
- **Selective Adam.** The optional Warp optimizer follows the visible-row update rule used by gsplat and associated with Taming 3DGS. Our scheduled switch carries over Adam's moments and step counters. [6, 7]
- **Resolution warm-up.** Training can start with smaller images and increase resolution at fixed milestones. This is similar to DashGaussian's progressive resolution idea. [8]
- **Sparse-crop training.** After densification, our schedule cycles through tile-aligned crops, keeps neighboring pixels for D-SSIM, and mixes in full-frame updates. The sparse-crop examples finish with a short full-frame polish.
- **Benchmark pruning.** The examples disable the reference implementation's screen-space size limit while retaining opacity and world-space size pruning. [9]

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

1. Kerbl et al. (2023). [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://arxiv.org/abs/2308.04079). ACM Transactions on Graphics.
2. Barron et al. (2022). [Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields](https://jonbarron.info/mipnerf360/). CVPR.
3. Schönberger and Frahm (2016). [Structure-from-Motion Revisited](https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html). CVPR.
4. Macklin (2022). [NVIDIA Warp](https://github.com/NVIDIA/warp). Software.
5. Radl et al. (2024). [StopThePop: Sorted Gaussian Splatting for View-Consistent Real-Time Rendering](https://arxiv.org/abs/2402.00525). ACM Transactions on Graphics.
6. Mallick et al. (2024). [Taming 3DGS: High-Quality Radiance Fields with Limited Resources](https://arxiv.org/abs/2406.15643).
7. gsplat contributors. [Selective Adam implementation](https://github.com/nerfstudio-project/gsplat/blob/main/gsplat/optimizers/selective_adam.py). Software.
8. Chen et al. (2025). [DashGaussian: Optimizing 3D Gaussian Splatting in 200 Seconds](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_DashGaussian_Optimizing_3D_Gaussian_Splatting_in_200_Seconds_CVPR_2025_paper.html). CVPR.
9. GraphDeco. [3DGS reference implementation, densification and pruning](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/scene/gaussian_model.py). Software.
