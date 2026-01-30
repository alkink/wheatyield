import argparse
import json
import logging
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

from cropnet.dataset.hrrr_computed_dataset import HRRRComputedDataset
from cropnet.dataset.usda_crop_dataset import USDACropDataset

from src import config
from src.models.cropnet_model import CropNetFusionModel

logger = logging.getLogger(__name__)


def _unwrap(item):
    if isinstance(item, (tuple, list)):
        return item[0]
    return item


def _parse_int_list(value: str) -> List[int]:
    if not value:
        return []
    return [int(v.strip()) for v in value.split(",") if v.strip()]


class CropNetMultiModal(Dataset):
    def __init__(
        self,
        base_dir: Path,
        config_file: Path,
        crop_type: str,
        sentinel_mode: str = "full",
        cutoff_month: int | None = None,
        random_cutoffs: List[int] | None = None,
        include_cutoff_feature: bool = False,
        max_grids: int = 0,
        grid_sampling: str = "first",
    ):
        self.base_dir = base_dir
        self.hrrr = HRRRComputedDataset(str(base_dir), str(config_file))
        self.usda = USDACropDataset(str(base_dir), str(config_file), crop_type=crop_type)

        records = json.load(config_file.open("r"))
        self.fips_codes = [str(r["FIPS"]).zfill(5) for r in records]
        self.years = [str(r["year"]) for r in records]
        self.sentinel_paths = [
            [str(base_dir / rel) for rel in r["data"]["sentinel"]]
            for r in records
        ]

        self.sentinel_mode = sentinel_mode
        self.cutoff_month = cutoff_month if cutoff_month else None
        self.random_cutoffs = [c for c in (random_cutoffs or []) if 1 <= c <= 12]
        self.include_cutoff_feature = include_cutoff_feature

        self.length = min(len(self.sentinel_paths), len(self.hrrr), len(self.usda))
        self.grid_sampling = grid_sampling
        self.max_grids = max_grids if max_grids > 0 else self._infer_max_grids()

    def __len__(self):
        return self.length

    def _infer_max_grids(self) -> int:
        max_grids = 0
        for file_paths, fips in zip(self.sentinel_paths, self.fips_codes):
            if not file_paths:
                continue
            file_path = file_paths[0]
            try:
                with h5py.File(file_path, "r") as hf:
                    group = hf[fips]
                    first_key = next(iter(group.keys()))
                    data = group[first_key]["data"]
                    max_grids = max(max_grids, data.shape[0])
            except Exception:
                continue
        return max_grids if max_grids > 0 else 1

    def _pad_grids(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (T, G, C, H, W)
        g = x.shape[1]
        if g >= self.max_grids:
            if g > self.max_grids:
                if self.grid_sampling == "random":
                    idx = torch.randperm(g)[: self.max_grids]
                else:
                    idx = torch.arange(self.max_grids)
                x = x[:, idx]
            mask = torch.ones(self.max_grids, dtype=torch.float32)
            return x, mask
        pad = self.max_grids - g
        pad_shape = (x.shape[0], pad, x.shape[2], x.shape[3], x.shape[4])
        padded = torch.cat([x, torch.zeros(pad_shape, dtype=x.dtype)], dim=1)
        mask = torch.cat([torch.ones(g), torch.zeros(pad)], dim=0)
        return padded, mask

    def _split_sentinel_paths(self, file_paths: List[str]) -> Dict[str, List[str]]:
        by_type: Dict[str, List[str]] = {}
        for path in file_paths:
            if "/AG/" in path or f"{os.sep}AG{os.sep}" in path:
                key = "AG"
            elif "/NDVI/" in path or f"{os.sep}NDVI{os.sep}" in path:
                key = "NDVI"
            else:
                key = "UNKNOWN"
            by_type.setdefault(key, []).append(path)
        return by_type

    def _monthly_mean_for_paths(self, file_paths: List[str], fips_code: str) -> np.ndarray:
        sums = [None] * 12
        counts = [0] * 12
        ref_shape = None
        for file_path in file_paths:
            with h5py.File(file_path, "r") as hf:
                group = hf[fips_code]
                for key in group.keys():
                    try:
                        month = int(str(key).split("-")[1])
                    except (IndexError, ValueError):
                        continue
                    data = group[key]["data"][:].astype(np.float32)
                    if ref_shape is None:
                        ref_shape = data.shape
                    idx = month - 1
                    if sums[idx] is None:
                        sums[idx] = data
                    else:
                        sums[idx] += data
                    counts[idx] += 1
        if ref_shape is None:
            raise ValueError(f"No Sentinel data for {fips_code}")
        out = []
        for idx in range(12):
            if counts[idx] == 0:
                out.append(np.zeros(ref_shape, dtype=np.float32))
            else:
                out.append(sums[idx] / counts[idx])
        return np.stack(out, axis=0)

    def _load_sentinel_full(self, idx: int):
        fips_code = self.fips_codes[idx]
        file_paths = self.sentinel_paths[idx]
        by_type = self._split_sentinel_paths(file_paths)
        type_order = [t for t in ("AG", "NDVI") if t in by_type] or list(by_type.keys())
        imgs = []
        for t in type_order:
            paths = by_type.get(t, [])
            if not paths:
                continue
            img = torch.from_numpy(self._monthly_mean_for_paths(paths, fips_code)).to(torch.float32)
            imgs.append(img)
        if not imgs:
            raise ValueError(f"No Sentinel data for {fips_code}")
        ref = imgs[0]
        if len(imgs) < len(type_order):
            while len(imgs) < len(type_order):
                imgs.append(torch.zeros_like(ref))
        merged = torch.cat(imgs, dim=-1)
        x = merged.permute(0, 1, 4, 2, 3)
        return x

    def _load_sentinel_quarters(self, idx: int, quarter_limit: int | None):
        fips_code = self.fips_codes[idx]
        file_paths = self.sentinel_paths[idx]
        by_type = self._split_sentinel_paths(file_paths)
        type_order = [t for t in ("AG", "NDVI") if t in by_type] or list(by_type.keys())
        max_quarters = max((len(v) for v in by_type.values()), default=0)

        quarter_imgs = []
        for quarter_idx in range(max_quarters):
            type_imgs = []
            for t in type_order:
                paths = by_type.get(t, [])
                if quarter_limit and quarter_idx >= quarter_limit:
                    type_imgs.append(None)
                    continue
                if quarter_idx >= len(paths):
                    type_imgs.append(None)
                    continue
                file_path = paths[quarter_idx]
                with h5py.File(file_path, "r") as hf:
                    groups = hf[fips_code]
                    grids_list = []
                    for d in groups.keys():
                        grids = groups[d]["data"]
                        grids_list.append(np.asarray(grids))
                    if not grids_list:
                        type_imgs.append(None)
                        continue
                    grids = torch.from_numpy(np.stack(grids_list)).to(torch.float32)
                    type_imgs.append(grids.mean(dim=0))

            ref = next((img for img in type_imgs if img is not None), None)
            if ref is None:
                quarter_imgs.append(None)
                continue
            filled = [img if img is not None else torch.zeros_like(ref) for img in type_imgs]
            if len(filled) > 1:
                quarter_imgs.append(torch.cat(filled, dim=-1))
            else:
                quarter_imgs.append(filled[0])

        ref = next((img for img in quarter_imgs if img is not None), None)
        if ref is None:
            raise ValueError(f"No Sentinel data for {fips_code}")
        filled = [img if img is not None else torch.zeros_like(ref) for img in quarter_imgs]
        x = torch.stack(filled).to(torch.float32)
        x = x.permute(0, 1, 4, 2, 3)
        return x

    def __getitem__(self, idx):
        cutoff_month = self.cutoff_month
        if self.random_cutoffs:
            cutoff_month = random.choice(self.random_cutoffs)
        if cutoff_month:
            cutoff_month = min(max(int(cutoff_month), 1), 12)
            quarter_limit = math.ceil(cutoff_month / 3.0)
        else:
            quarter_limit = None

        if self.sentinel_mode == "full":
            x = self._load_sentinel_full(idx)
        else:
            x = self._load_sentinel_quarters(idx, quarter_limit)
        x, grid_mask = self._pad_grids(x)
        ys, yl, _, _ = self.hrrr[idx]
        z, _, _ = self.usda[idx]

        if cutoff_month:
            if ys.dim() == 4:
                ys = ys.clone()
                ys[cutoff_month:] = 0
            if yl.dim() == 3:
                yl = yl.clone()
                yl[:, cutoff_month:, :] = 0

        # x: (T, G, C, H, W) or (T, C, H, W)
        # scale RGB-like values to [0, 1]
        x = x / 255.0

        # HRRR short-term: (M, D, G, P) -> (M*D, P)
        if ys.dim() == 4:
            ys = ys.mean(dim=2)
            m, d, p = ys.shape
            ys = ys.reshape(m * d, p)
        # scale large-magnitude weather values to stabilize training
        ys = ys / 1000.0

        # HRRR long-term: (Y, M, P) -> (Y*M, P)
        if yl.dim() == 3:
            y, m, p = yl.shape
            yl = yl.reshape(y * m, p)
        yl = yl / 1000.0

        if self.include_cutoff_feature and cutoff_month:
            cutoff_val = float(cutoff_month) / 12.0
            ys = torch.cat([ys, torch.full((ys.shape[0], 1), cutoff_val)], dim=-1)
            yl = torch.cat([yl, torch.full((yl.shape[0], 1), cutoff_val)], dim=-1)

        # USDA returns [production, yield] (log); take yield
        if z.numel() > 1:
            z = z[1]

        return x.float(), ys.float(), yl.float(), z.float(), grid_mask.float()


def _metrics(preds: torch.Tensor, targets: torch.Tensor):
    preds_np = preds.detach().cpu().numpy()
    targets_np = targets.detach().cpu().numpy()
    mae = np.mean(np.abs(preds_np - targets_np))
    rmse = float(np.sqrt(np.mean((preds_np - targets_np) ** 2)))
    ss_res = np.sum((targets_np - preds_np) ** 2)
    ss_tot = np.sum((targets_np - targets_np.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    # Success rates on the original yield scale (USDA values are log-transformed).
    preds_y = np.exp(preds_np)
    targets_y = np.exp(targets_np)
    mae_y = float(np.mean(np.abs(preds_y - targets_y)))
    rmse_y = float(np.sqrt(np.mean((preds_y - targets_y) ** 2)))
    rel_err = np.abs(preds_y - targets_y) / np.maximum(targets_y, 1e-6)
    acc_10pct = np.mean(rel_err <= 0.10)
    acc_5bu = np.mean(np.abs(preds_y - targets_y) <= 5.0)

    return {
        "mae": float(mae),
        "rmse": rmse,
        "r2": float(r2),
        "mae_y": mae_y,
        "rmse_y": rmse_y,
        "acc_10pct": float(acc_10pct),
        "acc_5bu": float(acc_5bu),
    }


def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    with torch.no_grad():
        preds_list, targets_list = [], []
        for batch in loader:
            if len(batch) == 5:
                x, ys, yl, z, grid_mask = batch
                grid_mask = grid_mask.to(device)
            else:
                x, ys, yl, z = batch
                grid_mask = None
            x, ys, yl, z = x.to(device), ys.to(device), yl.to(device), z.to(device)
            preds = model(x, ys, yl, grid_mask=grid_mask)
            preds_list.append(preds.cpu())
            targets_list.append(z.cpu())
        preds_all = torch.cat(preds_list)
        targets_all = torch.cat(targets_list)
        return _metrics(preds_all, targets_all)


def _format_eta(seconds: float) -> str:
    seconds = max(0, int(seconds))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _load_json_records(path: Path) -> List[dict]:
    with path.open("r") as f:
        return json.load(f)


def _usda_yield_from_record(
    base_dir: Path,
    record: dict,
    cache: Dict[str, pd.DataFrame],
) -> float | None:
    rel = record["data"]["USDA"]
    if rel not in cache:
        df = pd.read_csv(base_dir / rel)
        df["state_ansi"] = df["state_ansi"].astype(str).str.zfill(2)
        df["county_ansi"] = df["county_ansi"].astype(str).str.zfill(3)
        cache[rel] = df
    df = cache[rel]
    row = df[
        (df["state_ansi"] == record["state_ansi"])
        & (df["county_ansi"] == record["county_ansi"])
    ]
    if row.empty:
        return None
    val = row["YIELD, MEASURED IN BU / ACRE"].iloc[0]
    if pd.isna(val) or val <= 0:
        return None
    return float(val)


def _baseline_metrics(
    base_dir: Path,
    train_records: List[dict],
    test_records: List[dict],
) -> dict:
    cache: Dict[str, pd.DataFrame] = {}
    by_fips_year: Dict[Tuple[str, str], float] = {}
    by_fips: Dict[str, List[float]] = {}

    for rec in train_records:
        val = _usda_yield_from_record(base_dir, rec, cache)
        if val is None:
            continue
        key = (rec["FIPS"], rec["year"])
        by_fips_year[key] = val
        by_fips.setdefault(rec["FIPS"], []).append(val)

    mean_by_fips = {f: float(np.mean(v)) for f, v in by_fips.items() if v}

    targets = []
    baseline_mean = []
    baseline_last = []
    skipped = 0
    for rec in test_records:
        target = _usda_yield_from_record(base_dir, rec, cache)
        if target is None:
            skipped += 1
            continue
        fips = rec["FIPS"]
        year = int(rec["year"])
        mean_val = mean_by_fips.get(fips)
        if mean_val is None:
            skipped += 1
            continue
        last_val = by_fips_year.get((fips, str(year - 1)), mean_val)
        targets.append(target)
        baseline_mean.append(mean_val)
        baseline_last.append(last_val)

    if not targets:
        return {"skipped": skipped, "count": 0}

    targets_np = np.array(targets, dtype=np.float32)
    mean_np = np.array(baseline_mean, dtype=np.float32)
    last_np = np.array(baseline_last, dtype=np.float32)

    def _yield_metrics(preds_y):
        mae = float(np.mean(np.abs(preds_y - targets_np)))
        rmse = float(np.sqrt(np.mean((preds_y - targets_np) ** 2)))
        rel_err = np.abs(preds_y - targets_np) / np.maximum(targets_np, 1e-6)
        acc_10pct = float(np.mean(rel_err <= 0.10))
        acc_5bu = float(np.mean(np.abs(preds_y - targets_np) <= 5.0))
        return {"mae_y": mae, "rmse_y": rmse, "acc_10pct": acc_10pct, "acc_5bu": acc_5bu}

    return {
        "count": len(targets),
        "skipped": skipped,
        "mean": _yield_metrics(mean_np),
        "last_year": _yield_metrics(last_np),
    }


def _skill_score(mae_model: float, mae_baseline: float) -> float:
    denom = max(mae_baseline, 1e-6)
    return 100.0 * (1.0 - (mae_model / denom))


def _summarize_years(records: List[dict]) -> str:
    years = sorted({int(r["year"]) for r in records})
    return ",".join(str(y) for y in years) if years else "none"


def _log_model_metrics(label: str, metrics: dict) -> None:
    logger.info(
        "%s log: mae=%.3f rmse=%.3f r2=%.3f",
        label,
        metrics["mae"],
        metrics["rmse"],
        metrics["r2"],
    )
    logger.info(
        "%s yield: mae_y=%.3f rmse_y=%.3f acc_10pct=%.3f acc_5bu=%.3f",
        label,
        metrics["mae_y"],
        metrics["rmse_y"],
        metrics["acc_10pct"],
        metrics["acc_5bu"],
    )


def _log_baselines(baseline: dict, model_metrics: dict) -> None:
    if baseline.get("count", 0) <= 0:
        logger.info("Baseline: no usable records (skipped=%d).", baseline.get("skipped", 0))
        return
    logger.info("Baseline mean yield: %s", baseline["mean"])
    logger.info("Baseline last_year yield: %s", baseline["last_year"])
    logger.info("Skill score vs mean baseline: %.2f", _skill_score(model_metrics["mae_y"], baseline["mean"]["mae_y"]))
    logger.info(
        "Skill score vs last_year baseline: %.2f",
        _skill_score(model_metrics["mae_y"], baseline["last_year"]["mae_y"]),
    )


def _grid_layout_from_coords(coords: np.ndarray):
    centers = coords.mean(axis=1)
    lat = np.round(centers[:, 0], 6)
    lon = np.round(centers[:, 1], 6)
    lat_vals = sorted(set(lat.tolist()), reverse=True)
    lon_vals = sorted(set(lon.tolist()))
    rows = len(lat_vals)
    cols = len(lon_vals)
    positions = {}
    for idx, (la, lo) in enumerate(zip(lat, lon)):
        positions[idx] = (lat_vals.index(la), lon_vals.index(lo))
    return positions, rows, cols


def _load_mean_tiles(file_paths: List[str], fips_code: str):
    total = None
    count = 0
    coords = None
    for file_path in file_paths:
        with h5py.File(file_path, "r") as hf:
            group = hf[fips_code]
            for key in group.keys():
                data = group[key]["data"][:]
                if coords is None and "coordinates" in group[key]:
                    coords = group[key]["coordinates"][:]
                if total is None:
                    total = data.astype(np.float32)
                else:
                    total += data
                count += 1
    if total is None or count == 0:
        raise ValueError(f"No data found for {fips_code}")
    return total / count, coords


def _render_attention_overlay(
    tiles: np.ndarray,
    coords: np.ndarray,
    weights: np.ndarray,
    out_path: Path,
    alpha: float = 0.7,
    overlay_color: str = "blue",
):
    positions, rows, cols = _grid_layout_from_coords(coords)
    g, h, w, c = tiles.shape
    mosaic = np.zeros((rows * h, cols * w, c), dtype=np.uint8)
    heat = np.zeros((rows, cols), dtype=np.float32)
    for idx in range(g):
        r, cidx = positions[idx]
        mosaic[r * h : (r + 1) * h, cidx * w : (cidx + 1) * w] = tiles[idx].astype(np.uint8)
        heat[r, cidx] = weights[idx]
    if heat.max() > 0:
        heat = heat / heat.max()
    heat = np.repeat(np.repeat(heat, h, axis=0), w, axis=1)
    heat_rgb = np.zeros_like(mosaic, dtype=np.float32)
    if overlay_color == "blue":
        heat_rgb[..., 2] = heat * 255.0
    else:
        heat_rgb[..., 0] = heat * 255.0
    blended = (1 - alpha) * mosaic.astype(np.float32) + alpha * heat_rgb
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(blended.clip(0, 255).astype(np.uint8)).save(out_path)


def _render_attention_heatmap(
    coords: np.ndarray,
    weights: np.ndarray,
    out_path: Path,
):
    positions, rows, cols = _grid_layout_from_coords(coords)
    heat = np.zeros((rows, cols), dtype=np.float32)
    for idx in range(weights.shape[0]):
        r, cidx = positions[idx]
        heat[r, cidx] = weights[idx]
    if heat.max() > 0:
        heat = heat / heat.max()
    heat = (heat * 255.0).astype(np.uint8)
    heat = np.repeat(np.repeat(heat, 224, axis=0), 224, axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(heat).save(out_path)


def _render_gradcam_overlay(
    tiles: np.ndarray,
    coords: np.ndarray,
    cams: np.ndarray,
    out_path: Path,
    alpha: float = 0.6,
):
    positions, rows, cols = _grid_layout_from_coords(coords)
    g, h, w, c = tiles.shape
    mosaic = np.zeros((rows * h, cols * w, c), dtype=np.uint8)
    heat = np.zeros((rows * h, cols * w), dtype=np.float32)
    for idx in range(g):
        r, cidx = positions[idx]
        mosaic[r * h : (r + 1) * h, cidx * w : (cidx + 1) * w] = tiles[idx].astype(np.uint8)
        heat[r * h : (r + 1) * h, cidx * w : (cidx + 1) * w] = cams[idx]
    if heat.max() > 0:
        heat = heat / heat.max()
    heat_rgb = np.zeros_like(mosaic, dtype=np.float32)
    heat_rgb[..., 0] = heat * 255.0
    blended = (1 - alpha) * mosaic.astype(np.float32) + alpha * heat_rgb
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(blended.clip(0, 255).astype(np.uint8)).save(out_path)


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module, _inp, out):
        self.activations = out

    def _backward_hook(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, x, ys, yl, grid_mask):
        self.model.zero_grad(set_to_none=True)
        preds, spatial_w, temporal_w = self.model(x, ys, yl, return_attn=True, grid_mask=grid_mask)
        score = preds.sum()
        score.backward()
        grads = self.gradients
        acts = self.activations
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1))
        return cam, spatial_w, temporal_w, preds


def _select_sentinel_paths(dataset: CropNetMultiModal, idx: int) -> List[str]:
    file_paths = dataset.sentinel_paths[idx]
    by_type = dataset._split_sentinel_paths(file_paths)
    if "AG" in by_type:
        return by_type["AG"]
    if "NDVI" in by_type:
        return by_type["NDVI"]
    return file_paths


def _export_attention_maps(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    out_dir: Path,
    top_k: int = 5,
):
    if isinstance(dataset, Subset):
        base_ds = dataset.dataset
        indices = list(dataset.indices)
    else:
        base_ds = dataset
        indices = list(range(len(dataset)))

    if not isinstance(base_ds, CropNetMultiModal):
        logger.info("Attention export skipped: unsupported dataset type.")
        return

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    records = []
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
            preds, spatial_w, temporal_w = model(x, ys, yl, return_attn=True, grid_mask=grid_mask)
            pred = float(preds.squeeze().cpu())
            target = float(z.squeeze().cpu())
            err = abs(pred - target)
            spatial_w = spatial_w.squeeze(0).cpu().numpy()
            temporal_w = temporal_w.squeeze(0).cpu().numpy()
            records.append(
                {
                    "idx": indices[idx],
                    "pred": pred,
                    "target": target,
                    "err": err,
                    "spatial_w": spatial_w,
                    "temporal_w": temporal_w,
                }
            )

    if not records:
        return

    records_sorted = sorted(records, key=lambda r: r["err"])
    samples = records_sorted[:top_k] + records_sorted[-top_k:]
    for rank, rec in enumerate(samples, start=1):
        idx = rec["idx"]
        spatial_w = rec["spatial_w"]
        temporal_w = rec["temporal_w"]
        if spatial_w.ndim == 1:
            spatial_w = spatial_w[None, :]
        if temporal_w.ndim == 0:
            temporal_w = np.array([temporal_w], dtype=np.float32)
        weights = (temporal_w[:, None] * spatial_w).sum(axis=0)
        if weights.sum() > 0:
            weights = weights / weights.sum()

        fips = base_ds.fips_codes[idx]
        year = base_ds.years[idx]
        file_paths = _select_sentinel_paths(base_ds, idx)
        tiles, coords = _load_mean_tiles(file_paths, fips)
        if weights.shape[0] < tiles.shape[0]:
            pad = tiles.shape[0] - weights.shape[0]
            weights = np.concatenate([weights, np.zeros(pad, dtype=weights.dtype)])
        else:
            weights = weights[: tiles.shape[0]]
        out_path = out_dir / f"attn_{rank:02d}_fips{fips}_y{year}_err{rec['err']:.3f}.png"
        heat_path = out_dir / f"attn_{rank:02d}_fips{fips}_y{year}_err{rec['err']:.3f}.heat.png"
        _render_attention_overlay(tiles, coords, weights, out_path, overlay_color="blue")
        _render_attention_heatmap(coords, weights, heat_path)


def _export_gradcam_maps(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    out_dir: Path,
    top_k: int = 5,
):
    if isinstance(dataset, Subset):
        base_ds = dataset.dataset
        indices = list(dataset.indices)
    else:
        base_ds = dataset
        indices = list(range(len(dataset)))

    if not isinstance(base_ds, CropNetMultiModal):
        logger.info("Grad-CAM export skipped: unsupported dataset type.")
        return

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    records = []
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
            preds = model(x, ys, yl, grid_mask=grid_mask)
            pred = float(preds.squeeze().cpu())
            target = float(z.squeeze().cpu())
            err = abs(pred - target)
            records.append({"idx": indices[idx], "err": err})

    if not records:
        return

    records_sorted = sorted(records, key=lambda r: r["err"])
    samples = records_sorted[:top_k] + records_sorted[-top_k:]

    if getattr(model, "dual_stream", False):
        target_layer = model.image_encoder_ag.backbone[-2]
    else:
        target_layer = model.image_encoder.backbone[-2]
    cam_extractor = GradCAM(model, target_layer)

    for rank, rec in enumerate(samples, start=1):
        idx = rec["idx"]
        sample = base_ds[idx]
        if len(sample) == 5:
            x, ys, yl, z, grid_mask = sample
        else:
            x, ys, yl, z = sample
            grid_mask = None
        x = x.unsqueeze(0).float().to(device)
        ys = ys.unsqueeze(0).float().to(device)
        yl = yl.unsqueeze(0).float().to(device)
        grid_mask = grid_mask.unsqueeze(0).to(device) if grid_mask is not None else None

        with torch.enable_grad():
            cam, spatial_w, temporal_w, preds = cam_extractor(x, ys, yl, grid_mask)

        b, t, g, _, _, _ = x.shape
        cam = cam.reshape(b, t, g, cam.shape[-2], cam.shape[-1])[0]
        temporal_w = temporal_w.squeeze(0)
        spatial_w = spatial_w.squeeze(0)
        if temporal_w.numel() == 0:
            temporal_w = torch.ones(t, device=cam.device)
        if spatial_w.numel() == 0:
            spatial_w = torch.ones(t, g, device=cam.device)
        temporal_w = temporal_w.to(cam.device)
        spatial_w = spatial_w.to(cam.device)
        temporal_w = temporal_w / temporal_w.sum()
        spatial_mean = spatial_w.mean(dim=0)
        spatial_mean = spatial_mean / spatial_mean.sum()

        cams = []
        for gi in range(g):
            cam_g = (cam[:, gi] * temporal_w[:, None, None]).sum(dim=0)
            cam_g = cam_g * spatial_mean[gi]
            cam_g = cam_g.unsqueeze(0).unsqueeze(0)
            cam_g = F.interpolate(cam_g, size=(224, 224), mode="bilinear", align_corners=False)
            cam_g = cam_g.squeeze().detach().cpu().numpy()
            cams.append(cam_g)
        cams = np.stack(cams, axis=0)

        fips = base_ds.fips_codes[idx]
        year = base_ds.years[idx]
        file_paths = _select_sentinel_paths(base_ds, idx)
        tiles, coords = _load_mean_tiles(file_paths, fips)
        if cams.shape[0] < tiles.shape[0]:
            tiles = tiles[: cams.shape[0]]
            coords = coords[: cams.shape[0]]
        cams = cams[: tiles.shape[0]]
        out_path = out_dir / f"gradcam_{rank:02d}_fips{fips}_y{year}_err{rec['err']:.3f}.png"
        _render_gradcam_overlay(tiles, coords, cams, out_path)


def _infer_dims(dataset: Dataset) -> Tuple[int, int, int]:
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


def train(
    train_ds: Dataset,
    val_ds: Dataset,
    test_ds: Dataset,
    epochs: int,
    batch_size: int,
    lr: float,
    pretrained: bool,
    output_path: Path,
    dual_stream: bool | None = None,
    use_attention: bool = True,
    num_workers: int = 0,
    log_interval: int = 20,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_channels, ys_dim, yl_dim = _infer_dims(train_ds)
    model = CropNetFusionModel(
        image_channels,
        ys_dim,
        yl_dim,
        pretrained=pretrained,
        dual_stream=dual_stream,
        use_attention=use_attention,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    best_val = float("inf")
    total_steps = epochs * max(len(train_loader), 1)
    completed_steps = 0
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        total = 0.0
        for step, batch in enumerate(train_loader, start=1):
            if len(batch) == 5:
                x, ys, yl, z, grid_mask = batch
                grid_mask = grid_mask.to(device)
            else:
                x, ys, yl, z = batch
                grid_mask = None
            x, ys, yl, z = x.float().to(device), ys.float().to(device), yl.float().to(device), z.float().to(device)
            optimizer.zero_grad()
            preds = model(x, ys, yl, grid_mask=grid_mask)
            loss = loss_fn(preds, z.squeeze())
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
            completed_steps += 1
            if log_interval and step % log_interval == 0:
                elapsed = time.time() - start_time
                avg_step = elapsed / max(completed_steps, 1)
                eta_total = avg_step * max(total_steps - completed_steps, 0)
                eta_epoch = avg_step * max(len(train_loader) - step, 0)
                logger.info(
                    "Epoch %d step %d/%d loss=%.4f eta_epoch=%s eta_total=%s",
                    epoch,
                    step,
                    len(train_loader),
                    loss.item(),
                    _format_eta(eta_epoch),
                    _format_eta(eta_total),
                )

        train_loss = total / len(train_loader.dataset)
        val_metrics = None
        if len(val_loader.dataset) > 0:
            model.eval()
            with torch.no_grad():
                preds_list, targets_list = [], []
                for batch in val_loader:
                    if len(batch) == 5:
                        x, ys, yl, z, grid_mask = batch
                        grid_mask = grid_mask.to(device)
                    else:
                        x, ys, yl, z = batch
                        grid_mask = None
                    x, ys, yl, z = x.float().to(device), ys.float().to(device), yl.float().to(device), z.float().to(device)
                    preds = model(x, ys, yl, grid_mask=grid_mask)
                    preds_list.append(preds.cpu())
                    targets_list.append(z.cpu())
                val_preds = torch.cat(preds_list)
                val_targets = torch.cat(targets_list)
                val_metrics = _metrics(val_preds, val_targets)

        elapsed = time.time() - start
        if val_metrics is not None:
            logger.info(
                "Epoch %d: train_loss=%.4f val_mae=%.3f rmse=%.3f r2=%.3f mae_y=%.3f rmse_y=%.3f acc_10pct=%.3f acc_5bu=%.3f",
                epoch,
                train_loss,
                val_metrics["mae"],
                val_metrics["rmse"],
                val_metrics["r2"],
                val_metrics["mae_y"],
                val_metrics["rmse_y"],
                val_metrics["acc_10pct"],
                val_metrics["acc_5bu"],
            )
        else:
            logger.info("Epoch %d: train_loss=%.4f (no val set)", epoch, train_loss)
        logger.info("Epoch %d duration: %.1fs", epoch, elapsed)

        if val_metrics is None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state": model.state_dict()}, output_path)
        elif val_metrics["mae"] < best_val:
            best_val = val_metrics["mae"]
            output_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state": model.state_dict()}, output_path)

    model.load_state_dict(torch.load(output_path, map_location=device)["model_state"])
    test_metrics = _evaluate(model, test_loader, device)
    logger.info("Test metrics: %s", test_metrics)
    return test_metrics


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train a multi-modal CNN on CropNet data.")
    ap.add_argument("--base-dir", type=Path, default=Path("data") / "cropnet")
    ap.add_argument("--train-config", type=Path, required=True)
    ap.add_argument("--val-config", type=Path, required=True)
    ap.add_argument("--test-config", type=Path, required=True)
    ap.add_argument("--crop-type", type=str, default="Winter Wheat")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument(
        "--force-single-stream",
        action="store_true",
        help="Force a single encoder even when image_channels=6 (legacy checkpoints).",
    )
    ap.add_argument(
        "--legacy-mean-pool",
        action="store_true",
        help="Use legacy mean pooling (no attention layers) for old checkpoints.",
    )
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--log-interval", type=int, default=20)
    ap.add_argument("--max-train", type=int, default=0, help="Limit train samples for quick test")
    ap.add_argument("--max-val", type=int, default=0, help="Limit val samples for quick test")
    ap.add_argument("--max-test", type=int, default=0, help="Limit test samples for quick test")
    ap.add_argument("--dry-run", action="store_true", help="Load one batch and print shapes")
    ap.add_argument("--eval-only", action="store_true", help="Skip training and evaluate checkpoint")
    ap.add_argument("--cutoff-month", type=int, default=0, help="Use months 1..cutoff for in-season training")
    ap.add_argument("--random-cutoffs", type=str, default="", help="Comma-separated cutoff months (e.g., 3,6,9,12)")
    ap.add_argument("--cutoff-feature", action="store_true", help="Append cutoff fraction to HRRR features")
    ap.add_argument("--max-grids", type=int, default=0, help="Limit grids per county to reduce memory")
    ap.add_argument("--grid-sampling", type=str, default="first", choices=["first", "random"])
    ap.add_argument("--export-attn", action="store_true", help="Export attention heatmaps after eval")
    ap.add_argument("--attn-out", type=Path, default=Path("artifacts") / "attention_maps")
    ap.add_argument("--attn-count", type=int, default=5)
    ap.add_argument("--export-gradcam", action="store_true", help="Export Grad-CAM overlays after eval")
    ap.add_argument("--gradcam-out", type=Path, default=Path("artifacts") / "gradcam_maps")
    ap.add_argument("--gradcam-count", type=int, default=5)
    ap.add_argument(
        "--output",
        type=Path,
        default=config.ARTIFACTS_DIR / "models" / "cropnet_model.pt",
    )
    return ap.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    if args.num_workers > 0:
        torch.multiprocessing.set_sharing_strategy("file_system")
        logger.info("DataLoader sharing strategy: file_system")
    random_cutoffs = _parse_int_list(args.random_cutoffs)
    cutoff_month = args.cutoff_month if args.cutoff_month > 0 else None
    use_cutoff_feature = bool(args.cutoff_feature or cutoff_month or random_cutoffs)
    eval_cutoff = cutoff_month
    if use_cutoff_feature and eval_cutoff is None:
        eval_cutoff = 12
    sentinel_mode = "quarter" if (cutoff_month or random_cutoffs) else "full"

    if random_cutoffs:
        logger.info("In-season mode: random cutoffs=%s", random_cutoffs)
    if cutoff_month:
        logger.info("In-season mode: fixed cutoff=%d", cutoff_month)
    logger.info("Sentinel mode: %s", sentinel_mode)
    if args.max_grids:
        logger.info("Grid limit: %d (train sampling=%s)", args.max_grids, args.grid_sampling)

    train_ds = CropNetMultiModal(
        args.base_dir,
        args.train_config,
        args.crop_type,
        sentinel_mode=sentinel_mode,
        cutoff_month=None if random_cutoffs else eval_cutoff,
        random_cutoffs=random_cutoffs,
        include_cutoff_feature=use_cutoff_feature,
        max_grids=args.max_grids,
        grid_sampling=args.grid_sampling,
    )
    val_ds = CropNetMultiModal(
        args.base_dir,
        args.val_config,
        args.crop_type,
        sentinel_mode=sentinel_mode,
        cutoff_month=eval_cutoff,
        include_cutoff_feature=use_cutoff_feature,
        max_grids=args.max_grids,
        grid_sampling="first",
    )
    test_ds = CropNetMultiModal(
        args.base_dir,
        args.test_config,
        args.crop_type,
        sentinel_mode=sentinel_mode,
        cutoff_month=eval_cutoff,
        include_cutoff_feature=use_cutoff_feature,
        max_grids=args.max_grids,
        grid_sampling="first",
    )

    if args.max_train:
        train_ds = Subset(train_ds, list(range(min(args.max_train, len(train_ds)))))
    if args.max_val:
        val_ds = Subset(val_ds, list(range(min(args.max_val, len(val_ds)))))
    if args.max_test:
        test_ds = Subset(test_ds, list(range(min(args.max_test, len(test_ds)))))

    if args.dry_run:
        loader = DataLoader(train_ds, batch_size=2, shuffle=False, num_workers=args.num_workers)
        batch = next(iter(loader))
        if len(batch) == 5:
            x, ys, yl, z, grid_mask = batch
            logger.info(
                "Dry run batch shapes: x=%s ys=%s yl=%s z=%s grid_mask=%s",
                x.shape,
                ys.shape,
                yl.shape,
                z.shape,
                grid_mask.shape,
            )
        else:
            x, ys, yl, z = batch
            logger.info("Dry run batch shapes: x=%s ys=%s yl=%s z=%s", x.shape, ys.shape, yl.shape, z.shape)
        raise SystemExit(0)

    train_records = _load_json_records(args.train_config)
    val_records = _load_json_records(args.val_config)
    test_records = _load_json_records(args.test_config)
    if args.max_train:
        train_records = train_records[: min(args.max_train, len(train_records))]
    if args.max_test:
        test_records = test_records[: min(args.max_test, len(test_records))]
    if args.max_val:
        val_records = val_records[: min(args.max_val, len(val_records))]

    logger.info(
        "Split summary: train=%d years=%s val=%d years=%s test=%d years=%s",
        len(train_records),
        _summarize_years(train_records),
        len(val_records),
        _summarize_years(val_records),
        len(test_records),
        _summarize_years(test_records),
    )

    if args.eval_only:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        image_channels, ys_dim, yl_dim = _infer_dims(train_ds)
        model = CropNetFusionModel(
            image_channels,
            ys_dim,
            yl_dim,
            pretrained=args.pretrained,
            dual_stream=False if args.force_single_stream else None,
            use_attention=not args.legacy_mean_pool,
        ).to(device)
        model.load_state_dict(torch.load(args.output, map_location=device)["model_state"])
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        metrics = _evaluate(model, test_loader, device)
        logger.info("Eval-only test metrics: %s", metrics)
        _log_model_metrics("MODEL", metrics)
        baseline = _baseline_metrics(args.base_dir, train_records, test_records)
        _log_baselines(baseline, metrics)
        if args.export_attn:
            _export_attention_maps(
                model,
                test_ds,
                device,
                out_dir=args.attn_out,
                top_k=args.attn_count,
            )
        if args.export_gradcam:
            _export_gradcam_maps(
                model,
                test_ds,
                device,
                out_dir=args.gradcam_out,
                top_k=args.gradcam_count,
            )
        raise SystemExit(0)
    metrics = train(
        train_ds,
        val_ds,
        test_ds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        pretrained=args.pretrained,
        output_path=args.output,
        dual_stream=False if args.force_single_stream else None,
        use_attention=not args.legacy_mean_pool,
        num_workers=args.num_workers,
        log_interval=args.log_interval,
    )
    _log_model_metrics("MODEL", metrics)
    baseline = _baseline_metrics(args.base_dir, train_records, test_records)
    _log_baselines(baseline, metrics)
    if args.export_attn:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        image_channels, ys_dim, yl_dim = _infer_dims(train_ds)
        model = CropNetFusionModel(
            image_channels,
            ys_dim,
            yl_dim,
            pretrained=args.pretrained,
            dual_stream=False if args.force_single_stream else None,
            use_attention=not args.legacy_mean_pool,
        ).to(device)
        model.load_state_dict(torch.load(args.output, map_location=device)["model_state"])
        _export_attention_maps(
            model,
            test_ds,
            device,
            out_dir=args.attn_out,
            top_k=args.attn_count,
        )
    if args.export_gradcam:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        image_channels, ys_dim, yl_dim = _infer_dims(train_ds)
        model = CropNetFusionModel(
            image_channels,
            ys_dim,
            yl_dim,
            pretrained=args.pretrained,
            dual_stream=False if args.force_single_stream else None,
            use_attention=not args.legacy_mean_pool,
        ).to(device)
        model.load_state_dict(torch.load(args.output, map_location=device)["model_state"])
        _export_gradcam_maps(
            model,
            test_ds,
            device,
            out_dir=args.gradcam_out,
            top_k=args.gradcam_count,
        )
