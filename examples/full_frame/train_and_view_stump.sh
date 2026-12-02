# Train on the quarter-resolution Stump benchmark images.
gaussian-splatting train /home/faipc/datasets/MipNeRF-360-dataset/360_v2/stump \
  --images-dir images_4 \
  --split-strategy graphdeco \
  --image-downscale 1 \
  --resolution-warmup-steps \
  --no-screen-space-pruning \
  --device cuda \
  --no-sparse-crop-training \
  --iterations 30000 \
  --selective-adam-from-iter 15000 \
  --output-path outputs/stump/full_frame/training/model.pt

# Open the trained model in the interactive viewer.
gaussian-splatting inference outputs/stump/full_frame/training/model.pt \
  /home/faipc/datasets/MipNeRF-360-dataset/360_v2/stump \
  --max-view-size 1920

# Render the held-out views to PNG.
gaussian-splatting inference outputs/stump/full_frame/training/model.pt \
  /home/faipc/datasets/MipNeRF-360-dataset/360_v2/stump \
  --images-dir images_4 \
  --split-strategy graphdeco \
  --split test \
  --image-downscale 4 \
  --device cuda \
  --output-dir outputs/stump/full_frame/test-png
