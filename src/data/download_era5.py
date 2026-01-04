import logging
from pathlib import Path
from typing import Iterable

import cdsapi
from zipfile import ZipFile, is_zipfile

from src import config

logger = logging.getLogger(__name__)


def download_era5_monthly(
    years: Iterable[int] = config.YEARS,
    months: Iterable[int] = config.GROWING_MONTHS,
    variables=None,
    output_path: Path = config.RAW_DATA_DIR / "era5" / "era5_land_monthly_ks.nc",
) -> Path:
    """
    Download ERA5-Land monthly means for the Kansas bounding box.

    Requires a valid ~/.cdsapirc file with CDS API credentials.
    """
    if variables is None:
        variables = ["2m_temperature", "total_precipitation"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    request = {
        "product_type": "monthly_averaged_reanalysis",
        "variable": variables,
        "year": [str(y) for y in years],
        "month": [f"{m:02d}" for m in months],
        "time": "00:00",
        # CDS uses N, W, S, E
        "area": [config.KANSAS_BBOX[3], config.KANSAS_BBOX[0], config.KANSAS_BBOX[1], config.KANSAS_BBOX[2]],
        "format": "netcdf",
    }

    logger.info("Requesting ERA5-Land monthly data; this may take several minutes.")
    client.retrieve("reanalysis-era5-land-monthly-means", request, str(output_path))

    # Some CDS deliveries come as ZIP even if the extension is .nc; normalize to pure NetCDF
    if is_zipfile(output_path):
        with ZipFile(output_path) as zf:
            nc_members = [m for m in zf.namelist() if m.lower().endswith(".nc")]
            if not nc_members:
                raise FileNotFoundError("Downloaded ERA5 archive does not contain a .nc file.")
            extracted = Path(zf.extract(nc_members[0], output_path.parent))
        output_path.unlink()  # remove zip masquerading as .nc
        extracted.rename(output_path)
        logger.info("Extracted NetCDF from ZIP to %s", output_path)
    else:
        logger.info("Saved ERA5 data to %s", output_path)

    return output_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    download_era5_monthly()
