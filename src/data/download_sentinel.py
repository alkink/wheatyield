import calendar
import logging
import os
from pathlib import Path
from typing import Callable, Iterable, List, Optional

import geopandas as gpd
import pandas as pd
import rioxarray  # noqa: F401 - needed for .rio accessor
import stackstac
import xarray as xr
from pystac_client import Client
import planetary_computer as pc

from src import config

logger = logging.getLogger(__name__)


def _load_counties(path: Optional[Path] = None) -> gpd.GeoDataFrame:
    path = Path(path) if path else config.INTERIM_DATA_DIR / "kansas_counties.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run src/data/download_boundaries.py to fetch boundaries."
        )
    counties = gpd.read_parquet(path)
    counties = counties.to_crs(epsg=4326)
    return counties


def _signer(stac_url: str) -> Callable:
    if "planetarycomputer.microsoft.com" in stac_url:
        return pc.sign
    return lambda item: item


def _search_items(client: Client, year: int, month: int, max_cloud: int, sign_fn: Callable) -> List:
    last_day = calendar.monthrange(year, month)[1]
    date_range = f"{year}-{month:02d}-01/{year}-{month:02d}-{last_day}"
    search = client.search(
        collections=[config.SENTINEL_COLLECTION],
        bbox=config.KANSAS_BBOX,
        datetime=date_range,
        query={"eo:cloud_cover": {"lt": max_cloud}},
        max_items=200,
        limit=50,
    )
    items = list(search.get_items())
    # filter out items without proper projection metadata to avoid GDAL CRS errors
    items = [item for item in items if item.properties.get("proj:epsg")]
    return [sign_fn(item) for item in items]


def _compute_month_ndvi(items, resolution: int) -> xr.DataArray:
    stack = stackstac.stack(
        items,
        assets=["B04", "B08"],
        bounds=config.KANSAS_BBOX,
        resolution=resolution,
        # stackstac>=0.5 uses chunksize instead of chunks kwarg
        chunksize=1024,
        epsg=4326,
    )
    b4 = stack.sel(band="B04")
    b8 = stack.sel(band="B08")
    ndvi = (b8 - b4) / (b8 + b4)
    ndvi = ndvi.median("time", skipna=True)
    ndvi = ndvi.rio.write_crs("EPSG:4326")
    # materialize to avoid recomputing during per-county clips
    return ndvi.load()


def _aggregate_ndvi(
    ndvi: xr.DataArray, counties: gpd.GeoDataFrame, year: int, month: int
) -> List[dict]:
    rows: List[dict] = []
    for _, row in counties.iterrows():
        clipped = ndvi.rio.clip([row.geometry], counties.crs, drop=True)
        if clipped.size == 0:
            continue
        rows.append(
            {
                "year": year,
                "month": month,
                "geoid": row["GEOID"],
                "county": row["NAME"],
                "ndvi_mean": float(clipped.mean(skipna=True).values),
            }
        )
    return rows


def build_ndvi_features(
    years: Iterable[int] = config.YEARS,
    months: Iterable[int] = config.GROWING_MONTHS,
    counties_path: Optional[Path] = None,
    max_cloud: int = 40,
    resolution: int = 100,
    output_path: Path = config.INTERIM_DATA_DIR / "ndvi_features.parquet",
    save_rasters: bool = True,
    raster_dir: Path = config.INTERIM_DATA_DIR / "ndvi_rasters",
) -> Path:
    """
    Build county-level NDVI features and optionally save statewide monthly NDVI GeoTIFFs.
    """
    counties = _load_counties(counties_path)
    stac_url = os.getenv("STAC_URL", config.STAC_URL)
    client = Client.open(stac_url)
    sign_fn = _signer(stac_url)

    records: List[dict] = []
    raster_dir.mkdir(parents=True, exist_ok=True)

    for year in years:
        for month in months:
            items = _search_items(client, year, month, max_cloud, sign_fn)
            if not items:
                logger.warning("No Sentinel-2 items for %s-%02d", year, month)
                continue
            logger.info("Processing %d Sentinel-2 items for %s-%02d", len(items), year, month)
            try:
                ndvi = _compute_month_ndvi(items, resolution)
            except Exception as exc:  # noqa: BLE001 - log and continue
                logger.warning("Failed to build NDVI for %s-%02d: %s", year, month, exc)
                continue

            if save_rasters:
                raster_path = raster_dir / f"ndvi_{year}{month:02d}.tif"
                ndvi.rio.to_raster(raster_path)
                logger.info("Saved statewide NDVI raster to %s", raster_path)

            rows = _aggregate_ndvi(ndvi, counties, year, month)
            records.extend(rows)

    if not records:
        raise ValueError("No NDVI records produced. Check STAC access and filters.")

    df = pd.DataFrame(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.info("Saved NDVI features to %s", output_path)
    return output_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_ndvi_features()
