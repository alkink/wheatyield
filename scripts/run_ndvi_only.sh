#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="$(pwd)"
export PYTORCH_ALLOC_CONF=expandable_segments:True

# 1) Build configs for NDVI-only
python scripts/cropnet_build_configs.py --image-type NDVI --crop-type WinterWheat --require-hrrr

# 2) Train NDVI-only model (full set)
python -m src.models.train_cropnet \
  --base-dir data/cropnet \
  --train-config data/cropnet/ks_train.json \
  --val-config data/cropnet/ks_val.json \
  --test-config data/cropnet/ks_test.json \
  --crop-type "Winter Wheat" \
  --epochs 20 --batch-size 8 --num-workers 12 \
  --log-interval 10 --pretrained \
  --output artifacts/models/cropnet_ndvi.pt \
  --max-grids 8 --grid-sampling random

# 3) Eval + Grad-CAM
python -m src.models.train_cropnet \
  --base-dir data/cropnet \
  --train-config data/cropnet/ks_train.json \
  --val-config data/cropnet/ks_val.json \
  --test-config data/cropnet/ks_test.json \
  --crop-type "Winter Wheat" \
  --batch-size 4 --num-workers 0 \
  --eval-only --output artifacts/models/cropnet_ndvi.pt \
  --export-gradcam --gradcam-out artifacts/gradcam_maps_ndvi --gradcam-count 5 \
  --max-grids 8 --grid-sampling first --max-test 50

# 4) Figures
python scripts/cropnet_make_figures.py \
  --base-dir data/cropnet \
  --test-config data/cropnet/ks_test.json \
  --crop-type "Winter Wheat" \
  --checkpoint artifacts/models/cropnet_ndvi.pt \
  --out-dir artifacts/figures_ndvi \
  --max-grids 8 --grid-sampling first --max-test 50 \
  --batch-size 4 --num-workers 0
