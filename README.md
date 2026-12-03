# 3D Gaussian Splatting with Warp (3DGS Warp)

<p align="center">
  <a href="https://youtu.be/4ijGJdGzep0"><img src="docs/images/scene-preview.jpg" alt="Watch the 3DGS Warp demo on YouTube. Preview shows Garden and Counter renders."></a>
  <br>
  <a href="https://youtu.be/4ijGJdGzep0"><em>Watch the 1080p demo on YouTube</em></a>
</p>

**3DGS Warp** is an end-to-end implementation of 3D Gaussian Splatting [1], built from scratch in Python using NVIDIA Warp for GPU kernels. It trains scene models from COLMAP datasets, renders novel views, and exports Gaussian Splat PLY files for use in compatible viewers.

The renderer uses custom Warp kernels for projection, rasterization, and the backward pass. It fuses operations such as projection to reduce kernel launches and memory traffic, and uses Gaussian-tile culling, GPU radix sorting, and cooperative tile reductions to speed up rendering and training.

The [benchmark results](#results) report training time, held-out image quality, and rendering throughput across nine Mip-NeRF 360 scenes. The [example commands](examples/) reproduce the benchmark configurations, and the interactive Viser viewer lets you inspect datasets and navigate trained scenes.

**Why use 3DGS Warp?** The training code and custom GPU kernels are written in Python. NVIDIA Warp compiles those kernels for the GPU, so you can change and benchmark the renderer with ease. Across nine Mip-NeRF 360 scenes, 3DGS Warp averaged **9 min 9 s per scene** on an RTX 5090. The original 3DGS paper [1] reported **41 min 33 s per scene** on an RTX A6000.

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

The [examples](examples/) train the nine benchmark scenes, open the viewer, and export held-out renders.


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

**Video demo.** See camera fly-throughs of all nine benchmark scenes in 1080p. [Watch on YouTube](https://youtu.be/4ijGJdGzep0)

The Mip-NeRF 360 benchmark ran on a single NVIDIA GeForce RTX 5090. The [training examples](examples/) show the benchmark settings. Indoor scenes use half-resolution images and outdoor scenes use quarter-resolution images, matching the [original 3D Gaussian Splatting benchmark script](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/full_eval.py#L480-L489). The Graphdeco split holds out every eighth image in filename order.

The benchmark uses 30,000 iterations per scene with Warp tile reductions in the rasterizer backward pass and decoded-image caching enabled. Training time is the wall-clock duration of the CLI command, including dataset loading, evaluation after every 1,000 training iterations, and model and PLY export. PSNR, SSIM, and reconstruction loss are averaged over held-out views at step 30,000. The average weights each scene equally.

| Scene | Image scale | Training time (s) | Final Gaussians | PSNR (dB) ↑ | SSIM ↑ | Reconstruction loss ↓ |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| Bicycle | 1/4 | 712.29 | 6,060,356 | 25.048 | 0.756462 | 0.079980 |
| Bonsai | 1/2 | 415.06 | 1,272,106 | 32.191 | 0.942852 | 0.023138 |
| Counter | 1/2 | 463.88 | 1,234,010 | 29.035 | 0.909429 | 0.032676 |
| Flowers | 1/4 | 512.76 | 3,605,262 | 21.448 | 0.602302 | 0.125033 |
| Garden | 1/4 | 760.97 | 5,692,819 | 27.318 | 0.862840 | 0.049435 |
| Kitchen | 1/2 | 650.78 | 1,870,217 | 31.289 | 0.928681 | 0.028058 |
| Room | 1/2 | 446.15 | 1,612,436 | 31.527 | 0.921091 | 0.028635 |
| Stump | 1/4 | 498.43 | 4,720,812 | 26.446 | 0.763487 | 0.073657 |
| Treehill | 1/4 | 478.79 | 3,657,989 | 22.488 | 0.629806 | 0.111378 |
| **3DGS Warp Average** | — | **548.79** | 3,302,890 | **27.421** | 0.812995 | 0.061332 |
| **Original 3DGS paper average (30,000 iterations)** | — | 2,493 | — | 27.21 | **0.815** | — |

In the original paper *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, Kerbl et al. (2023) report an average training time of 41 min 33 s per scene on an NVIDIA RTX A6000. The 3dgs-warp runs used an NVIDIA GeForce RTX 5090.

### Inference FPS

Inference FPS was measured on the 30,000-iteration checkpoints from the
training table above on an NVIDIA GeForce RTX 5090. Each measurement covers
three passes over the held-out views after three warm-up frames. Timing includes rendering with cached world covariances and RGB
readback to the CPU. PNG export and browser display are outside the timed region.
The average weights each scene equally.

| Scene | 720p (1280 × 720) FPS | Full HD (1920 × 1080) FPS | Original resolution | Original FPS |
| --- | ---: | ---: | ---: | ---: |
| Bicycle | 122.0 | 94.9 | 4946 × 3286 | 20.4 |
| Bonsai | 278.9 | 183.0 | 3118 × 2078 | 78.3 |
| Counter | 250.0 | 168.6 | 3115 × 2076 | 76.8 |
| Flowers | 200.6 | 148.2 | 5025 × 3312 | 34.2 |
| Garden | 122.8 | 101.2 | 5187 × 3361 | 32.0 |
| Kitchen | 173.1 | 124.4 | 3115 × 2078 | 61.1 |
| Room | 251.9 | 167.0 | 3114 × 2075 | 73.1 |
| Stump | 181.7 | 134.4 | 4978 × 3300 | 23.3 |
| Treehill | 191.1 | 141.1 | 5068 × 3326 | 22.3 |
| **Average** | **196.9** | **140.3** | — | **46.8** |

---

## What changed from the original 3DGS paper?

- **Warp renderer.** We use NVIDIA Warp for fused projection, binning projected Gaussians into image tiles, and GPU radix sorting by tile and depth. The rasterizer composites each tile front to back and uses cooperative tile reductions to accumulate gradients in the backward pass. Where practical, we replace PyTorch operations with custom Warp kernels and fuse operations to reduce kernel launches and memory traffic. [1, 4]
- **Tile culling.** Before sorting, we skip Gaussian tile pairs whose maximum alpha is below the cutoff. This uses the same culling idea as StopThePop, with a conservative numerical margin. [5]
- **Selective Adam.** This optional Warp optimizer follows the visible-row update rule used by gsplat and associated with Taming 3DGS. Use `--selective-adam` from the start or `--selective-adam-from-iter N` to switch at iteration N and carry over Adam's moments and step counters. Dense Adam is the default. [6, 7]
- **Resolution warm-up.** This optional schedule starts training at a lower resolution and increases it at fixed milestones, similar to DashGaussian's progressive resolution schedule. Pass `--resolution-warmup-steps` with no values to disable it, as the benchmark examples do. [8]
- **Screen-space pruning.** The reference implementation's screen-space size limit is enabled by default. The benchmark examples use `--no-screen-space-pruning` to disable it while retaining opacity and world-space size pruning. [9]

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
