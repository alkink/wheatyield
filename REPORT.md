# Wheat Yield Prediction Report (Kansas)

## Summary
This project builds and evaluates deep learning models for county-level winter wheat yield prediction in Kansas using CropNet data. We train full-year and in-season variants, report error metrics on the original yield scale (bu/acre), and generate explainability visuals (temporal attention, Grad-CAM, and county error maps).

## Data
- Sentinel-2 imagery from CropNet (AG and NDVI, 224x224 tiles).
- HRRR computed weather features (daily + monthly aggregates).
- USDA county-level yield data (QuickStats → CropNet format).
- Region: Kansas counties (FIPS from TIGER/COUNTY).

## Models
- Backbone: ResNet18 image encoder(s).
- Spatial aggregation: attention pooling over tiles (G).
- Temporal aggregation: attention pooling over months/quarters (T).
- Weather: MLP for short- and long-term HRRR features.
- Fusion: concatenation of image + weather features, MLP head.

Two key model settings used in this report:
1) **Full-year AG+NDVI (dual-stream)**: separate encoders for AG and NDVI, fused before attention.
2) **In-season NDVI**: single-stream NDVI, random cutoffs with cutoff feature.

## Evaluation Setup
- Train: 2017–2020
- Val: 2021
- Test: 2022
- Evaluation subset: 50 test records (`--max-test 50`)
- Metrics reported on original yield scale: MAE_y, RMSE_y, R2, acc_10pct, acc_5bu.

## Results (Test, 2022 subset)

| Model | MAE_y | RMSE_y | R2 | acc_10pct | acc_5bu |
| --- | --- | --- | --- | --- | --- |
| full_year_agndvi_dual | 8.214 | 10.547 | 0.051 | 0.36 | 0.40 |
| full_year_ndvi | 8.757 | 11.242 | -0.167 | 0.32 | 0.34 |
| full_year_agndvi_legacy | 9.016 | 11.544 | -0.087 | 0.24 | 0.28 |
| inseason_ndvi | 8.671 | 10.653 | -0.011 | 0.32 | 0.34 |
| inseason_agndvi | 13.994 | 16.604 | -1.283 | 0.16 | 0.16 |

**Selected models for reporting:**
- **Full-year final:** `full_year_agndvi_dual` (best overall full-year performance).
- **In-season final:** `inseason_ndvi` (best in-season performance).

## Explainability Outputs
Full-year AG+NDVI:
- `artifacts/figures_agndvi/pred_vs_actual.png`
- `artifacts/figures_agndvi/temporal_attention.png`
- `artifacts/figures_agndvi/error_map.png`
- `artifacts/figures_agndvi/error_map_pct.png`
- `artifacts/gradcam_maps_agndvi/gradcam_*.png`

In-season NDVI:
- `artifacts/figures_inseason_ndvi/pred_vs_actual.png`
- `artifacts/figures_inseason_ndvi/temporal_attention.png`
- `artifacts/figures_inseason_ndvi/error_map.png`
- `artifacts/figures_inseason_ndvi/error_map_pct.png`
- `artifacts/gradcam_maps_inseason_ndvi/gradcam_*.png`

## Key Observations
- Full-year AG+NDVI dual-stream improves MAE_y and RMSE_y relative to NDVI-only full-year.
- In-season NDVI is stable; in-season AG+NDVI is unstable and underperforms.
- Temporal attention concentrates around late spring to summer months, consistent with crop growth stages.
- Error maps show regional variance; percent error highlights low-yield counties.

## Limitations
- Results are on a subset of 2022 test records (50).
- Year-to-year distribution shift can affect generalization.
- AG+NDVI in-season is sensitive to missing modality months.

## Next Steps (Optional)
- Add seed control for more stable comparisons.
- Try dual-stream with modality-specific temporal encoders.
- Increase max-grids or incorporate crop mask to reduce non-crop tiles.
