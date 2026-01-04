import logging
from pathlib import Path
from typing import Optional

import geopandas as gpd
import pandas as pd
import rioxarray  # noqa: F401
import xarray as xr
from zipfile import ZipFile, is_zipfile

from src import config

logger = logging.getLogger(__name__)


def _load_counties(path: Optional[Path]) -> gpd.GeoDataFrame:
    path = Path(path) if path else config.INTERIM_DATA_DIR / "kansas_counties.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run src/data/download_boundaries.py first."
        )
    counties = gpd.read_parquet(path).to_crs(epsg=4326)
    return counties


def _normalize_variables(ds: xr.Dataset) -> xr.Dataset:
    # Handle common variable names from ERA5-Land monthly means
    rename_map = {}
    if "t2m" in ds.variables:
        rename_map["t2m"] = "t2m_c"
    if "tp" in ds.variables:
        rename_map["tp"] = "total_precip_mm"
    if "temperature_2m" in ds.variables:
        rename_map["temperature_2m"] = "t2m_c"
    if "total_precipitation" in ds.variables:
        rename_map["total_precipitation"] = "total_precip_mm"

    ds = ds.rename(rename_map)
    if "longitude" in ds.dims and "latitude" in ds.dims:
        ds = ds.rename({"longitude": "lon", "latitude": "lat"})
    if "valid_time" in ds.dims:
        ds = ds.rename({"valid_time": "time"})
    ds = ds.rio.write_crs("EPSG:4326")

    if "t2m_c" in ds:
        ds["t2m_c"] = ds["t2m_c"] - 273.15  # K to C
    if "total_precip_mm" in ds:
        # ERA5 precipitation is in meters for monthly means
        ds["total_precip_mm"] = ds["total_precip_mm"] * 1000.0

    return ds


def aggregate_era5_to_counties(
    era5_path: Path = config.RAW_DATA_DIR / "era5" / "era5_land_monthly_ks.nc",
    counties_path: Optional[Path] = None,
    output_path: Path = config.INTERIM_DATA_DIR / "era5_features.parquet",
) -> Path:
    if not Path(era5_path).exists():
        raise FileNotFoundError(f"{era5_path} not found. Run src/data/download_era5.py.")

    # Handle cases where the file is actually a ZIP archive delivered by CDS
    if is_zipfile(era5_path):
        with ZipFile(era5_path) as zf:
            nc_members = [m for m in zf.namelist() if m.lower().endswith(".nc")]
            if not nc_members:
                raise FileNotFoundError("ERA5 archive does not contain a .nc file.")
            extracted = Path(zf.extract(nc_members[0], era5_path.parent))
        era5_path.unlink()
        extracted.rename(era5_path)
        logger.info("Extracted NetCDF from ZIP to %s", era5_path)

    counties = _load_counties(counties_path)

    # Explicit engine because default may fail without netCDF4/h5netcdf autodetect
    ds = xr.open_dataset(era5_path, engine="netcdf4")
    ds = _normalize_variables(ds)
    ds = ds.rio.set_spatial_dims(x_dim="lon", y_dim="lat")

    records = []
    for ts in ds.time.values:
        timestamp = pd.to_datetime(ts)
        slice_ds = ds.sel(time=ts)
        for _, row in counties.iterrows():
            clipped = slice_ds.rio.clip([row.geometry], counties.crs, drop=True)
            record = {
                "year": int(timestamp.year),
                "month": int(timestamp.month),
                "geoid": str(row["GEOID"]),
                "county": row["NAME"],
            }
            if "t2m_c" in clipped:
                record["t2m_c"] = float(clipped["t2m_c"].mean(skipna=True).values)
            if "total_precip_mm" in clipped:
                record["total_precip_mm"] = float(
                    clipped["total_precip_mm"].mean(skipna=True).values
                )
            records.append(record)

    df = pd.DataFrame(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.info("Saved ERA5 aggregates to %s", output_path)
    return output_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    aggregate_era5_to_counties()
