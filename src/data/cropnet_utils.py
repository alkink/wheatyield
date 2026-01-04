import logging
from pathlib import Path
from typing import List, Optional

import geopandas as gpd

from src import config

logger = logging.getLogger(__name__)


def get_kansas_fips(counties_path: Optional[Path] = None) -> List[str]:
    """
    Return Kansas county FIPS codes as zero-padded strings.
    """
    path = Path(counties_path) if counties_path else config.INTERIM_DATA_DIR / "kansas_counties.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run src/data/download_boundaries.py first."
        )
    counties = gpd.read_parquet(path)
    fips = counties["GEOID"].astype(str).tolist()
    logger.info("Loaded %d Kansas county FIPS codes.", len(fips))
    return fips
