# Train on the half-resolution Counter benchmark images.
gaussian-splatting train /home/faipc/datasets/MipNeRF-360-dataset/360_v2/counter \
  --images-dir images_2 \
  --split-strategy graphdeco \
  --image-downscale 1 \
  --resolution-warmup-steps \
  --no-screen-space-pruning \
  --device cuda \
  --no-sparse-crop-training \
  --iterations 30000 \
  --selective-adam-from-iter 15000 \
  --output-path outputs/counter/full_frame/training/model.pt

# Open the trained model in the interactive viewer.
gaussian-splatting inference outputs/counter/full_frame/training/model.pt \
  /home/faipc/datasets/MipNeRF-360-dataset/360_v2/counter \
  --max-view-size 1280

# Render the held-out views to PNG.
gaussian-splatting inference outputs/counter/full_frame/training/model.pt \
  /home/faipc/datasets/MipNeRF-360-dataset/360_v2/counter \
  --images-dir images_2 \
  --split-strategy graphdeco \
  --split test \
  --image-downscale 2 \
  --device cuda \
  --output-dir outputs/counter/full_frame/test-png
