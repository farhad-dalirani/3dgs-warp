# Train on the half-resolution Counter benchmark images.
# The last 500 of the 25,500 iterations use full frames for polishing.
gaussian-splatting train /home/faipc/datasets/MipNeRF-360-dataset/360_v2/counter \
  --images-dir images_2 \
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
  --output-path outputs/counter/training/model.pt

# Open the trained model in the interactive viewer.
gaussian-splatting inference outputs/counter/training/model.pt \
  /home/faipc/datasets/MipNeRF-360-dataset/360_v2/counter \
  --max-view-size 1280

# Render the held-out views to PNG.
gaussian-splatting inference outputs/counter/training/model.pt \
  /home/faipc/datasets/MipNeRF-360-dataset/360_v2/counter \
  --images-dir images_2 \
  --split-strategy graphdeco \
  --split test \
  --image-downscale 2 \
  --device cuda \
  --output-dir outputs/counter/test-png
