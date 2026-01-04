import argparse
import logging
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src import config
from src.models.cropnet_model import CropNetFusionModel

logger = logging.getLogger(__name__)


def _to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    return np.array(x)


class HFCropNetDataset(Dataset):
    def __init__(self, dataset_name: str, split: str, image_keys: List[str],
                 ys_key: str, yl_key: str, target_key: str):
        self.ds = load_dataset(dataset_name, split=split)
        self.image_keys = image_keys
        self.ys_key = ys_key
        self.yl_key = yl_key
        self.target_key = target_key
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.ds)

    def _image_to_tensor(self, img):
        # HF Image -> PIL or dict with "bytes"/"path"; ToTensor handles PIL/np
        if isinstance(img, dict) and "bytes" in img:
            from PIL import Image
            import io
            img = Image.open(io.BytesIO(img["bytes"])).convert("RGB")
        return self.to_tensor(_to_numpy(img))

    def __getitem__(self, idx):
        row = self.ds[idx]
        imgs = []
        for key in self.image_keys:
            imgs.append(self._image_to_tensor(row[key]))
        x = torch.cat(imgs, dim=0)

        ys = _to_numpy(row[self.ys_key]).astype(np.float32)
        yl = _to_numpy(row[self.yl_key]).astype(np.float32)
        z = float(row[self.target_key])

        ys = ys.reshape(-1) if ys.ndim > 1 else ys
        yl = yl.reshape(-1) if yl.ndim > 1 else yl

        return x, torch.from_numpy(ys), torch.from_numpy(yl), torch.tensor(z, dtype=torch.float32)


def _metrics(preds: torch.Tensor, targets: torch.Tensor):
    preds_np = preds.detach().cpu().numpy()
    targets_np = targets.detach().cpu().numpy()
    mae = np.mean(np.abs(preds_np - targets_np))
    rmse = float(np.sqrt(np.mean((preds_np - targets_np) ** 2)))
    ss_res = np.sum((targets_np - preds_np) ** 2)
    ss_tot = np.sum((targets_np - targets_np.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"mae": float(mae), "rmse": rmse, "r2": float(r2)}


def train(dataset_name: str, train_split: str, val_split: str, test_split: str,
          image_keys: List[str], ys_key: str, yl_key: str, target_key: str,
          epochs: int, batch_size: int, lr: float, pretrained: bool, output_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = HFCropNetDataset(dataset_name, train_split, image_keys, ys_key, yl_key, target_key)
    val_ds = HFCropNetDataset(dataset_name, val_split, image_keys, ys_key, yl_key, target_key)
    test_ds = HFCropNetDataset(dataset_name, test_split, image_keys, ys_key, yl_key, target_key)

    sample_x, sample_ys, sample_yl, _ = train_ds[0]
    model = CropNetFusionModel(
        image_channels=sample_x.shape[0],
        ys_dim=int(sample_ys.numel()),
        yl_dim=int(sample_yl.numel()),
        pretrained=pretrained,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    best_val = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, ys, yl, z in train_loader:
            x, ys, yl, z = x.to(device), ys.to(device), yl.to(device), z.to(device)
            optimizer.zero_grad()
            preds = model(x, ys, yl)
            loss = loss_fn(preds, z)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
        train_loss = total / len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            preds_list, targets_list = [], []
            for x, ys, yl, z in val_loader:
                x, ys, yl, z = x.to(device), ys.to(device), yl.to(device), z.to(device)
                preds = model(x, ys, yl)
                preds_list.append(preds.cpu())
                targets_list.append(z.cpu())
            val_preds = torch.cat(preds_list)
            val_targets = torch.cat(targets_list)
            val_metrics = _metrics(val_preds, val_targets)

        logger.info(
            "Epoch %d: train_loss=%.4f val_mae=%.3f rmse=%.3f r2=%.3f",
            epoch,
            train_loss,
            val_metrics["mae"],
            val_metrics["rmse"],
            val_metrics["r2"],
        )

        if val_metrics["mae"] < best_val:
            best_val = val_metrics["mae"]
            output_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state": model.state_dict()}, output_path)

    model.load_state_dict(torch.load(output_path)["model_state"])
    model.eval()
    with torch.no_grad():
        preds_list, targets_list = [], []
        for x, ys, yl, z in test_loader:
            x, ys, yl, z = x.to(device), ys.to(device), yl.to(device), z.to(device)
            preds = model(x, ys, yl)
            preds_list.append(preds.cpu())
            targets_list.append(z.cpu())
        test_preds = torch.cat(preds_list)
        test_targets = torch.cat(targets_list)
        test_metrics = _metrics(test_preds, test_targets)
    logger.info("Test metrics: %s", test_metrics)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train CNN on CropNet HF dataset.")
    ap.add_argument("--dataset", default="CropNet/CropNet")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="validation")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--image-keys", default="NDVI", help="Comma-separated image keys (e.g., NDVI,AG)")
    ap.add_argument("--ys-key", default="ys")
    ap.add_argument("--yl-key", default="yl")
    ap.add_argument("--target-key", default="z")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--output", type=Path, default=config.ARTIFACTS_DIR / "models" / "cropnet_hf.pt")
    return ap.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    image_keys = [k.strip() for k in args.image_keys.split(",") if k.strip()]
    train(
        dataset_name=args.dataset,
        train_split=args.train_split,
        val_split=args.val_split,
        test_split=args.test_split,
        image_keys=image_keys,
        ys_key=args.ys_key,
        yl_key=args.yl_key,
        target_key=args.target_key,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        pretrained=args.pretrained,
        output_path=args.output,
    )
