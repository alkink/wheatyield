import argparse
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src import config

logger = logging.getLogger(__name__)


class SimpleCNN(nn.Module):
    def __init__(self, in_channels: int, dropout: float = 0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        feats = self.encoder(x)
        return self.head(feats).squeeze(-1)


def _load_dataset(
    npz_path: Path,
    meta_path: Path,
    train_years=(2017, 2018, 2019, 2020, 2021),
    val_years=(2022,),
    test_years=(2023,),
):
    npz = np.load(npz_path)
    X = npz["X"]
    y = npz["y"]
    meta = pd.read_parquet(meta_path)
    assert len(meta) == len(X)

    def _split(years):
        idx = meta["year"].isin(years).to_numpy().nonzero()[0]
        return torch.from_numpy(X[idx]), torch.from_numpy(y[idx])

    return _split(train_years), _split(val_years), _split(test_years)


def _metrics(preds: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    preds_np = preds.detach().cpu().numpy()
    targets_np = targets.detach().cpu().numpy()
    mae = np.mean(np.abs(preds_np - targets_np))
    rmse = float(np.sqrt(np.mean((preds_np - targets_np) ** 2)))
    # simple r2
    ss_res = np.sum((targets_np - preds_np) ** 2)
    ss_tot = np.sum((targets_np - targets_np.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"mae": float(mae), "rmse": rmse, "r2": float(r2)}


def train_cnn(
    npz_path: Path = config.PROCESSED_DATA_DIR / "cnn_dataset.npz",
    meta_path: Path = config.PROCESSED_DATA_DIR / "cnn_metadata.parquet",
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    model_output: Path = config.ARTIFACTS_DIR / "models" / "cnn_model.pt",
) -> Tuple[Dict[str, float], Dict[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (Xtr, ytr), (Xv, yv), (Xte, yte) = _load_dataset(npz_path, meta_path)

    train_loader = DataLoader(
        TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(TensorDataset(Xv, yv), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(Xte, yte), batch_size=batch_size, shuffle=False)

    model = SimpleCNN(in_channels=Xtr.shape[1]).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            optim.step()
            total_loss += loss.item() * len(xb)
        train_loss = total_loss / len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            val_preds, val_targets = [], []
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                val_preds.append(preds.cpu())
                val_targets.append(yb.cpu())
            val_preds = torch.cat(val_preds)
            val_targets = torch.cat(val_targets)
            val_metrics = _metrics(val_preds, val_targets)

        logger.info("Epoch %d: train_loss=%.4f val_mae=%.3f rmse=%.3f r2=%.3f",
                    epoch, train_loss, val_metrics["mae"], val_metrics["rmse"], val_metrics["r2"])

        if val_metrics["mae"] < best_val:
            best_val = val_metrics["mae"]
            model_output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state": model.state_dict()}, model_output)

    # Final test evaluation
    model.load_state_dict(torch.load(model_output)["model_state"])
    model.eval()
    with torch.no_grad():
        preds_list, targets_list = [], []
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb)
            preds_list.append(preds.cpu())
            targets_list.append(yb.cpu())
        preds_all = torch.cat(preds_list)
        targets_all = torch.cat(targets_list)
        test_metrics = _metrics(preds_all, targets_all)

    logger.info("Test metrics: %s", test_metrics)
    return val_metrics, test_metrics


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train CNN on NDVI + ERA5 patches.")
    ap.add_argument("--npz", type=Path, default=config.PROCESSED_DATA_DIR / "cnn_dataset.npz")
    ap.add_argument("--meta", type=Path, default=config.PROCESSED_DATA_DIR / "cnn_metadata.parquet")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    return ap.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    train_cnn(
        npz_path=args.npz,
        meta_path=args.meta,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
