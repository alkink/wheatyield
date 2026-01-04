import logging
from pathlib import Path
from typing import Iterable, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config

logger = logging.getLogger(__name__)


def _get_feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in {"yield_bu_acre", "county_name", "year", "geoid"}]


def train_model(
    data_path: Path = config.PROCESSED_DATA_DIR / "model_features.parquet",
    test_years: Iterable[int] = (2023, 2024),
    model_type: str = "rf",
    model_output: Path = config.ARTIFACTS_DIR / "models" / "yield_model.joblib",
) -> Tuple[dict, dict]:
    if not Path(data_path).exists():
        raise FileNotFoundError(f"{data_path} not found. Run feature builder first.")

    df = pd.read_parquet(data_path)
    features = _get_feature_columns(df)

    train_df = df[~df["year"].isin(test_years)]
    test_df = df[df["year"].isin(test_years)]

    if train_df.empty or test_df.empty:
        raise ValueError("Train or test split is empty. Check years and data coverage.")

    if model_type == "gbr":
        model = GradientBoostingRegressor(random_state=42)
    else:
        model = RandomForestRegressor(
            n_estimators=400, max_depth=None, min_samples_leaf=1, random_state=42, n_jobs=-1
        )

    logger.info(
        "Training %s model on %d samples with %d features",
        model.__class__.__name__,
        len(train_df),
        len(features),
    )
    model.fit(train_df[features], train_df["yield_bu_acre"])

    preds = model.predict(test_df[features])
    metrics = {
        "mae": float(mean_absolute_error(test_df["yield_bu_acre"], preds)),
        "rmse": float(np.sqrt(mean_squared_error(test_df["yield_bu_acre"], preds))),
        "r2": float(r2_score(test_df["yield_bu_acre"], preds)),
    }
    logger.info("Test metrics: %s", metrics)

    model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_output)
    logger.info("Saved model to %s", model_output)

    feature_importance = {}
    if hasattr(model, "feature_importances_"):
        feature_importance = {
            feat: float(imp) for feat, imp in zip(features, model.feature_importances_)
        }

    results = {
        "metrics": metrics,
        "test_years": list(test_years),
        "model_type": model.__class__.__name__,
        "n_features": len(features),
        "n_train": len(train_df),
        "n_test": len(test_df),
    }
    return results, feature_importance


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train_model()
