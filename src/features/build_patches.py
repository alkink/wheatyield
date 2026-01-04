import logging
from pathlib import Path
from typing import Iterable, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import rioxarray  # noqa: F401
import xarray as xr
from skimage.transform import resize

from src import config

logger = logging.getLogger(__name__)


def _load_counties(path: Optional[Path] = None) -> gpd.GeoDataFrame:
    path = Path(path) if path else config.INTERIM_DATA_DIR / "kansas_counties.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing counties file at {path}")
    gdf = gpd.read_parquet(path).to_crs(epsg=4326)
    return gdf


def _load_era5_features(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing ERA5 features at {path}")
    return pd.read_parquet(path)


def _load_usda(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing USDA yield at {path}")
    return pd.read_csv(path)


def _load_ndvi_raster(year: int, month: int, raster_dir: Path) -> xr.DataArray:
    path = raster_dir / f"ndvi_{year}{month:02d}.tif"
    if not path.exists():
        raise FileNotFoundError(f"NDVI raster not found: {path}")
    da = xr.open_dataarray(path)
    if "band" in da.dims:
        da = da.squeeze("band")
    return da


def _clip_and_resize(
    da: xr.DataArray,
    geometry,
    target_hw: Tuple[int, int],
) -> np.ndarray:
    clipped = da.rio.clip([geometry], crs=da.rio.crs, drop=True)
    arr = clipped.data
    arr = np.nan_to_num(arr, nan=0.0)
    # Normalize NDVI safe bounds
    arr = np.clip(arr, -1.0, 1.0)
    resized = resize(arr, target_hw, order=1, mode="constant", cval=0, anti_aliasing=False)
    return resized.astype(np.float32)


def build_cnn_dataset(
    years: Iterable[int] = config.YEARS,
    months: Iterable[int] = config.GROWING_MONTHS,
    raster_dir: Path = config.INTERIM_DATA_DIR / "ndvi_rasters",
    counties_path: Optional[Path] = None,
    era5_path: Path = config.INTERIM_DATA_DIR / "era5_features.parquet",
    usda_path: Path = config.RAW_DATA_DIR / "usda_wheat_yield.csv",
    output_npz: Path = config.PROCESSED_DATA_DIR / "cnn_dataset.npz",
    output_meta: Path = config.PROCESSED_DATA_DIR / "cnn_metadata.parquet",
    target_hw: Tuple[int, int] = (64, 64),
) -> Tuple[Path, Path]:
    counties = _load_counties(counties_path)
    era5 = _load_era5_features(era5_path)
    usda = _load_usda(usda_path)

    # Prepare ERA5 aggregates per county-year
    era5_avg = (
        era5.groupby(["geoid", "year"])
        .agg(
            t2m_c_mean=("t2m_c", "mean"),
            precip_mm_mean=("total_precip_mm", "mean"),
        )
        .reset_index()
    )

    samples = []
    metas = []

    for _, county in counties.iterrows():
        geoid = county["GEOID"]
        geom = county.geometry
        county_name = county["NAME"]
        county_yields = usda[usda["geoid"] == geoid]
        if county_yields.empty:
            continue

        for year in years:
            row = county_yields[county_yields["year"] == year]
            if row.empty:
                continue

            ndvi_channels = []
            missing_month = False
            for month in months:
                try:
                    ndvi_da = _load_ndvi_raster(year, month, raster_dir)
                    chip = _clip_and_resize(ndvi_da, geom, target_hw)
                    ndvi_channels.append(chip)
                except FileNotFoundError:
                    logger.warning("Missing NDVI raster for %s-%02d; skipping sample %s", year, month, geoid)
                    missing_month = True
                    break
            if missing_month:
                continue

            weather = era5_avg[(era5_avg["geoid"] == geoid) & (era5_avg["year"] == year)]
            if weather.empty:
                logger.warning("Missing ERA5 aggregates for %s-%s", geoid, year)
                continue

            t2m = weather.iloc[0]["t2m_c_mean"]
            precip = weather.iloc[0]["precip_mm_mean"]
            # Create constant channels for weather
            t2m_channel = np.full(target_hw, t2m, dtype=np.float32)
            precip_channel = np.full(target_hw, precip, dtype=np.float32)

            channels = ndvi_channels + [t2m_channel, precip_channel]
            sample_arr = np.stack(channels, axis=0)  # (C, H, W)

            samples.append(sample_arr)
            metas.append(
                {
                    "geoid": geoid,
                    "county": county_name,
                    "year": year,
                    "yield_bu_acre": float(row.iloc[0]["yield_bu_acre"]),
                }
            )

    if not samples:
        raise ValueError("No CNN samples built. Check NDVI rasters and ERA5 inputs.")

    X = np.stack(samples, axis=0).astype(np.float32)
    y = np.array([m["yield_bu_acre"] for m in metas], dtype=np.float32)

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, X=X, y=y)
    pd.DataFrame(metas).to_parquet(output_meta, index=False)

    logger.info("Saved CNN dataset to %s (X:%s, y:%s)", output_npz, X.shape, y.shape)
    logger.info("Saved metadata to %s", output_meta)
    return output_npz, output_meta


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_cnn_dataset()
