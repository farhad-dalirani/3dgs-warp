# Train 3D Gaussian Splatting
# The last 500 of the 25,500 iterations use full frames for polishing.
gaussian-splatting train \
  /home/faipc/datasets/MipNeRF-360-dataset/360_v2/bicycle \
  --images-dir images_4 \
  --split-strategy graphdeco \
  --image-downscale 1 \
  --device cuda \
  --sparse-crop-training \
  --iterations 25500 \
  --resolution-warmup-steps 8500 \
  --densify-until-iter 13000 \
  --selective-adam-from-iter 13000 \
  --no-screen-space-pruning \
  --crop-polish-steps 500 \
  --output-path outputs/bicycle/training/model.pt

# Interactive inference
gaussian-splatting inference outputs/bicycle/training/model.pt \
  /home/faipc/datasets/MipNeRF-360-dataset/360_v2/bicycle \
  --max-view-size 1920

# Render the held-out views to PNG.
gaussian-splatting inference outputs/bicycle/training/model.pt \
  /home/faipc/datasets/MipNeRF-360-dataset/360_v2/bicycle \
  --images-dir images_4 \
  --split-strategy graphdeco \
  --split test \
  --image-downscale 4 \
  --device cuda \
  --output-dir outputs/bicycle/test-png
