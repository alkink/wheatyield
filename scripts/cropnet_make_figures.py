#!/usr/bin/env python3
import argparse
import json
import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import geopandas as gpd

from src.models.cropnet_model import CropNetFusionModel
from src.models.train_cropnet import CropNetMultiModal

logger = logging.getLogger(__name__)


def _parse_int_list(value: str) -> List[int]:
    if not value:
        return []
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def _infer_dims(dataset: torch.utils.data.Dataset) -> Tuple[int, int, int]:
    sample = dataset[0]
    if len(sample) == 5:
        x, ys, yl, _, _ = sample
    else:
        x, ys, yl, _ = sample
    if x.dim() == 5:
        image_channels = x.shape[2]
    elif x.dim() == 4:
        image_channels = x.shape[1]
    elif x.dim() == 3:
        image_channels = x.shape[0]
    else:
        image_channels = x.shape[-1]
    ys_dim = ys.shape[-1]
    yl_dim = yl.shape[-1]
    return image_channels, ys_dim, yl_dim


def _label_for_t(t: int) -> List[str]:
    if t == 12:
        return ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    if t == 4:
        return ["Q1", "Q2", "Q3", "Q4"]
    return [str(i + 1) for i in range(t)]


def _plot_temporal_attention(attn: np.ndarray, out_path: Path) -> None:
    mean = attn.mean(axis=0)
    std = attn.std(axis=0)
    labels = _label_for_t(attn.shape[1])
    x = np.arange(len(labels))

    plt.figure(figsize=(7, 4))
    plt.plot(x, mean, color="#1f77b4", linewidth=2)
    plt.fill_between(x, mean - std, mean + std, color="#1f77b4", alpha=0.2)
    plt.xticks(x, labels)
    plt.ylabel("Attention weight")
    plt.xlabel("Time")
    plt.title("Temporal Attention (Mean ± Std)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def _plot_scatter(pred_y: np.ndarray, true_y: np.ndarray, out_path: Path) -> None:
    plt.figure(figsize=(5, 5))
    plt.scatter(true_y, pred_y, s=18, alpha=0.6, color="#ff7f0e", edgecolors="none")
    min_val = min(true_y.min(), pred_y.min())
    max_val = max(true_y.max(), pred_y.max())
    plt.plot([min_val, max_val], [min_val, max_val], color="#1f77b4", linestyle="--")
    if true_y.size > 1:
        slope, intercept = np.polyfit(true_y, pred_y, 1)
        x_fit = np.linspace(min_val, max_val, 100)
        y_fit = slope * x_fit + intercept
        plt.plot(x_fit, y_fit, color="#444444", linewidth=1.5)
    mae = np.mean(np.abs(pred_y - true_y))
    rmse = np.sqrt(np.mean((pred_y - true_y) ** 2))
    ss_res = np.sum((true_y - pred_y) ** 2)
    ss_tot = np.sum((true_y - true_y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    fit_text = ""
    if true_y.size > 1:
        fit_text = f"fit: y={slope:.2f}x+{intercept:.2f}\\n"
    plt.text(
        0.05,
        0.95,
        f"{fit_text}MAE={mae:.2f}\\nRMSE={rmse:.2f}\\nR2={r2:.2f}",
        transform=plt.gca().transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )
    plt.xlabel("Actual yield (bu/acre)")
    plt.ylabel("Predicted yield (bu/acre)")
    plt.title("Predicted vs Actual")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def _label_top_counties(gdf: gpd.GeoDataFrame, value_col: str, label_col: str, top_k: int = 10) -> None:
    subset = gdf.dropna(subset=[value_col]).nlargest(top_k, value_col)
    for _, row in subset.iterrows():
        point = row.geometry.representative_point()
        value = row[value_col]
        label = row[label_col]
        plt.text(
            point.x,
            point.y,
            f"{label}\\n{value:.1f}",
            fontsize=6,
            ha="center",
            va="center",
            color="black",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7),
        )


def _plot_error_map(geo_path: Path, errors: pd.DataFrame, out_path: Path) -> None:
    if not geo_path.exists():
        logger.warning("County boundaries not found at %s; skipping error map.", geo_path)
        return
    gdf = gpd.read_parquet(geo_path)
    gdf["GEOID"] = gdf["GEOID"].astype(str).str.zfill(5)
    merged = gdf.merge(errors, left_on="GEOID", right_on="fips", how="left")

    plt.figure(figsize=(7, 6))
    merged.plot(
        column="err_y",
        cmap="magma",
        linewidth=0.2,
        edgecolor="#333333",
        legend=True,
        missing_kwds={"color": "#dddddd", "label": "Missing"},
    )
    _label_top_counties(merged, "err_y", "NAME", top_k=10)
    plt.title("Absolute Error by County (bu/acre)")
    plt.axis("off")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def _plot_error_map_pct(geo_path: Path, errors: pd.DataFrame, out_path: Path) -> None:
    if not geo_path.exists():
        logger.warning("County boundaries not found at %s; skipping percent error map.", geo_path)
        return
    gdf = gpd.read_parquet(geo_path)
    gdf["GEOID"] = gdf["GEOID"].astype(str).str.zfill(5)
    merged = gdf.merge(errors, left_on="GEOID", right_on="fips", how="left")

    plt.figure(figsize=(7, 6))
    merged.plot(
        column="err_pct",
        cmap="viridis",
        linewidth=0.2,
        edgecolor="#333333",
        legend=True,
        missing_kwds={"color": "#dddddd", "label": "Missing"},
    )
    _label_top_counties(merged, "err_pct", "NAME", top_k=10)
    plt.title("Absolute Percent Error by County (%)")
    plt.axis("off")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate CropNet evaluation figures.")
    ap.add_argument("--base-dir", type=Path, default=Path("data") / "cropnet")
    ap.add_argument("--test-config", type=Path, required=True)
    ap.add_argument("--crop-type", type=str, default="Winter Wheat")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts") / "figures")
    ap.add_argument(
        "--metrics-csv",
        type=Path,
        default=None,
        help="Optional metrics CSV to update with the current run.",
    )
    ap.add_argument("--model-name", type=str, default="model", help="Label for metrics CSV row.")
    ap.add_argument("--counties-path", type=Path, default=Path("data") / "interim" / "kansas_counties.parquet")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--max-grids", type=int, default=0)
    ap.add_argument("--grid-sampling", type=str, default="first", choices=["first", "random"])
    ap.add_argument("--cutoff-month", type=int, default=0)
    ap.add_argument("--random-cutoffs", type=str, default="")
    ap.add_argument("--cutoff-feature", action="store_true")
    ap.add_argument("--pretrained", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO)
    if args.num_workers > 0:
        torch.multiprocessing.set_sharing_strategy("file_system")

    random_cutoffs = _parse_int_list(args.random_cutoffs)
    cutoff_month = args.cutoff_month if args.cutoff_month > 0 else None
    use_cutoff_feature = bool(args.cutoff_feature or cutoff_month or random_cutoffs)
    eval_cutoff = cutoff_month
    if use_cutoff_feature and eval_cutoff is None:
        eval_cutoff = 12
    sentinel_mode = "quarter" if (cutoff_month or random_cutoffs) else "full"

    test_ds = CropNetMultiModal(
        args.base_dir,
        args.test_config,
        args.crop_type,
        sentinel_mode=sentinel_mode,
        cutoff_month=eval_cutoff,
        include_cutoff_feature=use_cutoff_feature,
        max_grids=args.max_grids,
        grid_sampling=args.grid_sampling,
    )
    if args.max_test:
        test_ds = Subset(test_ds, list(range(min(args.max_test, len(test_ds)))))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_channels, ys_dim, yl_dim = _infer_dims(test_ds)
    model = CropNetFusionModel(image_channels, ys_dim, yl_dim, pretrained=args.pretrained).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device)["model_state"])

    loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)

    preds, targets, fips_list, year_list = [], [], [], []
    temporal_weights = []

    model.eval()
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            if len(batch) == 5:
                x, ys, yl, z, grid_mask = batch
                grid_mask = grid_mask.to(device)
            else:
                x, ys, yl, z = batch
                grid_mask = None
            x, ys, yl, z = x.to(device), ys.to(device), yl.to(device), z.to(device)
            pred, _, temporal_w = model(x, ys, yl, return_attn=True, grid_mask=grid_mask)

            preds.append(float(pred.squeeze().cpu()))
            targets.append(float(z.squeeze().cpu()))
            temporal_weights.append(temporal_w.squeeze(0).cpu().numpy())

            base_ds = test_ds.dataset if isinstance(test_ds, Subset) else test_ds
            base_idx = test_ds.indices[idx] if isinstance(test_ds, Subset) else idx
            fips_list.append(base_ds.fips_codes[base_idx])
            year_list.append(base_ds.years[base_idx])

    preds = np.array(preds)
    targets = np.array(targets)
    temporal_weights = np.stack(temporal_weights)

    preds_y = np.exp(preds)
    targets_y = np.exp(targets)
    err_y = np.abs(preds_y - targets_y)
    err_pct = np.abs(preds_y - targets_y) / np.maximum(targets_y, 1e-6) * 100.0

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(
        {
            "fips": fips_list,
            "year": year_list,
            "pred_log": preds,
            "target_log": targets,
            "pred_y": preds_y,
            "target_y": targets_y,
            "err_y": err_y,
            "err_pct": err_pct,
        }
    )
    df.to_csv(out_dir / "predictions.csv", index=False)

    _plot_temporal_attention(temporal_weights, out_dir / "temporal_attention.png")
    _plot_scatter(preds_y, targets_y, out_dir / "pred_vs_actual.png")

    err_by_county = df.groupby("fips", as_index=False)["err_y"].mean()
    err_pct_by_county = df.groupby("fips", as_index=False)["err_pct"].mean()
    _plot_error_map(args.counties_path, err_by_county, out_dir / "error_map.png")
    _plot_error_map_pct(args.counties_path, err_pct_by_county, out_dir / "error_map_pct.png")

    if args.metrics_csv is not None:
        row = {
            "model": args.model_name,
            "mae_y": float(np.mean(np.abs(preds_y - targets_y))),
            "rmse_y": float(np.sqrt(np.mean((preds_y - targets_y) ** 2))),
            "r2": float(
                1 - np.sum((targets_y - preds_y) ** 2) / np.sum((targets_y - targets_y.mean()) ** 2)
            ),
            "acc_10pct": float(
                np.mean(np.abs(preds_y - targets_y) / np.maximum(targets_y, 1e-6) <= 0.10)
            ),
            "acc_5bu": float(np.mean(np.abs(preds_y - targets_y) <= 5.0)),
        }
        metrics_df = pd.DataFrame([row])
        if args.metrics_csv.exists():
            existing = pd.read_csv(args.metrics_csv)
            metrics_df = pd.concat([existing, metrics_df], ignore_index=True)
        args.metrics_csv.parent.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(args.metrics_csv, index=False)
        logger.info("Updated metrics CSV at %s", args.metrics_csv)

    logger.info("Saved figures to %s", out_dir)


if __name__ == "__main__":
    main()
