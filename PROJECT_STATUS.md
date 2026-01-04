# WheatProject Status

This file summarizes the current state of the project, data sources, scripts, and model modes.

## Overview
- Goal: county-level winter wheat yield prediction for Kansas.
- Input modalities: Sentinel-2 imagery (NDVI and optionally AG), HRRR computed weather, USDA yield.
- Output: yearly county yield (log scale in model; reported on original bu/acre scale).
- Environment: local Python (no Colab).

## Data sources
- USDA QuickStats: county-level yield and production.
- Sentinel-2 CropNet imagery: 224x224 tiles (AG and NDVI).
- HRRR computed dataset: daily + monthly weather parameters.

## Data layout (local)
- `data/cropnet/Sentinel/data/{NDVI|AG}/{year}/KS/*.h5`
- `data/cropnet/HRRR/data/{year}/KS/*.csv`
- `data/cropnet/USDA/data/WinterWheat/{year}/USDA_WinterWheat_County_{year}.csv`
- Configs: `data/cropnet/ks_train.json`, `data/cropnet/ks_val.json`, `data/cropnet/ks_test.json`

## Key scripts
- `scripts/cropnet_build_configs.py`
  - Build train/val/test JSON configs.
  - Supports `--image-type NDVI`, `AG`, or `AG+NDVI`.
- `scripts/cropnet_build_usda_from_quickstats.py`
  - Builds CropNet-format USDA CSVs from QuickStats.
- `scripts/cropnet_check_configs.py`
  - Sanity check that all referenced files exist.
- `src/models/train_cropnet.py`
  - Training + eval for CropNet multi-modal CNN.
  - Baselines and skill score reported.
  - ETA logging added.

## Training modes
### Full-year mode (default)
- Sentinel uses full time series across all quarters.
- HRRR uses all 12 months.
- Train/eval yields a yearly prediction.

### In-season mode (random cutoff)
- Use `--random-cutoffs 3,6,9,12` to sample different cutoff months.
- Sentinel uses quarter averages with zero padding after cutoff.
- HRRR months after cutoff are zeroed.
- Optional cutoff feature: `--cutoff-feature`.

### Fixed cutoff (in-season)
- Use `--cutoff-month 6` (or 3/9/12) to simulate partial-year data.

## Metrics reported
- Log scale: `mae`, `rmse`, `r2`
- Yield scale (bu/acre): `mae_y`, `rmse_y`
- Success rates: `acc_10pct`, `acc_5bu`
- Baselines:
  - Mean baseline (avg prior years per county)
  - Last-year baseline
  - Skill score: `100 * (1 - MAE_model / MAE_baseline)`

## Recent results (NDVI only, full-year)
- Train: 2017-2021
- Test: 2022
- Example test metrics:
  - `mae_y ~ 8.22`, `rmse_y ~ 10.63`
  - `acc_10pct ~ 0.36`, `acc_5bu ~ 0.45`
  - `r2 ~ 0.13`
  - Skill score vs mean baseline: +17.6

## AG+NDVI notes
- AG+NDVI is supported by building configs with `--image-type AG+NDVI`.
- The current loader merges AG and NDVI channels; full-year uses per-type temporal average.
- Initial AG+NDVI run improved over baseline but did not beat NDVI-only.

## Common commands
Build configs (full-year, NDVI):
```
python scripts/cropnet_build_configs.py --image-type NDVI --crop-type WinterWheat --require-hrrr --train-years 2017,2018,2019,2020,2021 --val-years "" --test-years 2022
```

Train full-year NDVI:
```
python -m src.models.train_cropnet --base-dir data/cropnet --train-config data/cropnet/ks_train.json --val-config data/cropnet/ks_val.json --test-config data/cropnet/ks_test.json --crop-type "Winter Wheat" --epochs 20 --batch-size 8 --num-workers 2 --log-interval 10 --pretrained --output artifacts/models/cropnet_fullyear.pt
```

Eval:
```
python -m src.models.train_cropnet --base-dir data/cropnet --train-config data/cropnet/ks_train.json --val-config data/cropnet/ks_val.json --test-config data/cropnet/ks_test.json --crop-type "Winter Wheat" --batch-size 8 --num-workers 2 --eval-only --output artifacts/models/cropnet_fullyear.pt
```

Train in-season (random cutoffs):
```
python -m src.models.train_cropnet --base-dir data/cropnet --train-config data/cropnet/ks_train.json --val-config data/cropnet/ks_val.json --test-config data/cropnet/ks_test.json --crop-type "Winter Wheat" --epochs 20 --batch-size 8 --num-workers 2 --random-cutoffs 3,6,9,12 --log-interval 10 --pretrained --output artifacts/models/cropnet_inseason.pt
```

Eval in-season for a specific cutoff:
```
python -m src.models.train_cropnet --base-dir data/cropnet --train-config data/cropnet/ks_train.json --val-config data/cropnet/ks_val.json --test-config data/cropnet/ks_test.json --crop-type "Winter Wheat" --batch-size 8 --num-workers 2 --eval-only --cutoff-month 6 --output artifacts/models/cropnet_inseason.pt
```

## Open items
- Decide final reporting mode (full-year vs in-season).
- Optionally add NDVI anomaly and seasonal metrics as extra features for interpretability.
