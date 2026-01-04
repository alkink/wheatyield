#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="$(pwd)"

mkdir -p artifacts/eval

declare -a MODELS=(
  "agndvi_dual:artifacts/models/cropnet_agndvi_dual.pt"
  "fullyear:artifacts/models/cropnet_fullyear.pt"
  "ndvi:artifacts/models/cropnet_ndvi.pt"
)

for entry in "${MODELS[@]}"; do
  name="${entry%%:*}"
  path="${entry#*:}"
  echo "=== Evaluating ${name} (${path}) ==="
  python -m src.models.train_cropnet \
    --base-dir data/cropnet \
    --train-config data/cropnet/ks_train.json \
    --val-config data/cropnet/ks_val.json \
    --test-config data/cropnet/ks_test.json \
    --crop-type "Winter Wheat" \
    --batch-size 4 --num-workers 0 \
    --eval-only --output "${path}" \
    --max-grids 8 --grid-sampling first \
    | tee "artifacts/eval/${name}.log"
  echo ""
done
