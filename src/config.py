from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Project-level parameters
STATE_ALPHA = "KS"
STATE_FIPS = "20"
YEARS = list(range(2017, 2025))
# Focus months for the wheat growing season (March-June)
GROWING_MONTHS = [3, 4, 5, 6]

# External data sources
TIGER_COUNTY_ZIP = (
    "https://www2.census.gov/geo/tiger/TIGER2018/COUNTY/tl_2018_us_county.zip"
)
SENTINEL_COLLECTION = "sentinel-2-l2a"
# Kansas bounding box: west, south, east, north
KANSAS_BBOX = (-102.0517, 36.9931, -94.5884, 40.0031)
STAC_URL = "https://earth-search.aws.element84.com/v1"

# QuickStats API
USDA_API_URL = "https://quickstats.nass.usda.gov/api/api_GET/"
USDA_ENV_KEY = "USDA_NASS_API_KEY"
