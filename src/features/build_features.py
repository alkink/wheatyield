import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from src import config

logger = logging.getLogger(__name__)


def _pivot_feature(df: pd.DataFrame, value_col: str, prefix: str) -> pd.DataFrame:
    pivoted = (
        df.pivot_table(index=["geoid", "year"], columns="month", values=value_col)
        .rename(columns=lambda m: f"{prefix}_m{int(m):02d}")
        .reset_index()
    )
    return pivoted


def build_feature_table(
    ndvi_path: Path = config.INTERIM_DATA_DIR / "ndvi_features.parquet",
    era5_path: Path = config.INTERIM_DATA_DIR / "era5_features.parquet",
    yield_path: Path = config.RAW_DATA_DIR / "usda_wheat_yield.csv",
    output_path: Path = config.PROCESSED_DATA_DIR / "model_features.parquet",
    dropna: bool = True,
    require_ndvi: bool = True,
) -> Path:
    missing = []
    for p in [ndvi_path, era5_path, yield_path]:
        if not Path(p).exists():
            missing.append(p)
    if missing:
        if require_ndvi or any(Path(m).name != "ndvi_features.parquet" for m in missing):
            raise FileNotFoundError(f"Missing input file(s): {missing}")
        logger.warning("NDVI features missing; continuing with ERA5-only features.")

    era5 = pd.read_parquet(era5_path)
    yields = pd.read_csv(yield_path)
    # Normalize key dtypes
    yields["geoid"] = yields["geoid"].astype(str)
    yields["year"] = yields["year"].astype(int)
    era5["geoid"] = era5["geoid"].astype(str)
    era5["year"] = era5["year"].astype(int)

    ndvi_pivot = None
    if Path(ndvi_path).exists():
        ndvi = pd.read_parquet(ndvi_path)
        ndvi["geoid"] = ndvi["geoid"].astype(str)
        ndvi["year"] = ndvi["year"].astype(int)
        ndvi_pivot = _pivot_feature(ndvi, "ndvi_mean", "ndvi")

    t2m_pivot = _pivot_feature(era5, "t2m_c", "t2m")
    precip_pivot = _pivot_feature(era5, "total_precip_mm", "precip")

    dataset = yields[["geoid", "year", "county_name", "yield_bu_acre"]]
    if ndvi_pivot is not None:
        dataset = dataset.merge(ndvi_pivot, on=["geoid", "year"], how="left")
    dataset = (
        dataset.merge(t2m_pivot, on=["geoid", "year"], how="left")
        .merge(precip_pivot, on=["geoid", "year"], how="left")
    )

    if dropna:
        dataset = dataset.dropna()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(output_path, index=False)
    logger.info("Saved combined feature table to %s", output_path)
    return output_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_feature_table()
