# Train 3D Gaussian Splatting 
gaussian-splatting train \
  /home/faipc/datasets/MipNeRF-360-dataset/360_v2/bicycle \
  --images-dir images_4 \
  --split-strategy graphdeco \
  --image-downscale 1 \
  --resolution-warmup-steps \
  --no-screen-space-pruning \
  --device cuda \
  --iterations 30000 \
  --output-path outputs/bicycle/images4-graphdeco-no-screen-pruning/model.pt


# Interactive Inferece
gaussian-splatting inference outputs/bicycle/images4-graphdeco-no-screen-pruning/model.pt  /home/faipc/datasets/MipNeRF-360-dataset/360_v2/bicycle 