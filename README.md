# 3D Gaussian Splatting From Scratch

## Introduction

This repository provides a complete, from-scratch implementation of **3D Gaussian Splatting for Real-Time Radiance Field Rendering** [1].

The goal is to provide a clean, accessible, and extensible codebase for understanding, experimenting with, and building on 3D Gaussian Splatting.

- **Built entirely from scratch**: all major components are implemented without relying on an existing 3DGS codebase.
- **Fully configurable**: training, rendering, optimization, and model parameters can be easily customized.
- **Easy to modify and extend**: the codebase is structured with experimentation and research in mind.
- **Thoroughly documented**: implementations are accompanied by documentation to make the underlying ideas and algorithms easier to follow.


## Quick Installation

## Quick Installation

### 1. Create a virtual environment

``` bash
make venv
```

### 2. Activate it

``` bash
source .venv/bin/activate
```

### 3. Install Dependencies and CUDA-Enabled PyTorch

``` bash
make install-gpu
make install-dev
```
If you want to change the version of cuda enabled torch (currently CUDA 12.8), you can modify install-gpu section in `Makefile`.

### 4. Verify GPU support

``` bash
make check-gpu
```

## How To Use

### Training

### Inference

## Results

## License
Released under the MIT License. For used datasets, please check their respective licenses.

## References
```
- Kerbl, B., Kopanas, G., Leimkühler, T. and Drettakis, G., 2023. 3d gaussian splatting for real-time radiance field rendering. ACM Trans. Graph., 42(4), pp.139-1.
```

