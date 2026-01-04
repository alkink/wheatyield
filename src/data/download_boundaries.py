import logging
from pathlib import Path
from typing import Optional
import requests
import geopandas as gpd
from zipfile import ZipFile

from src import config


logger = logging.getLogger(__name__)


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with dest.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)


def download_county_boundaries(force: bool = False, target_epsg: int = 4326) -> Path:
    """
    Download TIGER/2018 county boundaries and save Kansas subset.

    Returns the path to the Kansas counties parquet file.
    """
    raw_zip = config.RAW_DATA_DIR / "tiger" / "tl_2018_us_county.zip"
    extracted_dir = raw_zip.parent
    kansas_path = config.INTERIM_DATA_DIR / "kansas_counties.parquet"

    if kansas_path.exists() and not force:
        logger.info("Kansas county boundaries already exist at %s", kansas_path)
        return kansas_path

    if (not raw_zip.exists()) or force:
        logger.info("Downloading TIGER county boundaries from %s", config.TIGER_COUNTY_ZIP)
        _download_file(config.TIGER_COUNTY_ZIP, raw_zip)

    # Extract shapefile
    with ZipFile(raw_zip) as zf:
        zf.extractall(extracted_dir)

    shapefile = extracted_dir / "tl_2018_us_county.shp"
    if not shapefile.exists():
        raise FileNotFoundError(f"Expected shapefile not found at {shapefile}")

    counties = gpd.read_file(shapefile)
    kansas = counties[counties["STATEFP"] == config.STATE_FIPS].copy()
    kansas = kansas.to_crs(epsg=target_epsg)

    config.INTERIM_DATA_DIR.mkdir(parents=True, exist_ok=True)
    kansas.to_parquet(kansas_path, index=False)
    logger.info("Saved Kansas county boundaries to %s", kansas_path)
    return kansas_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    download_county_boundaries()
