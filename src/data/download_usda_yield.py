import logging
import os
from pathlib import Path
from typing import Iterable, List

import pandas as pd
import requests

from src import config

logger = logging.getLogger(__name__)


def _clean_value(value: str) -> float:
    return float(value.replace(",", "")) if isinstance(value, str) else float(value)


def fetch_usda_wheat_yield(years: Iterable[int] = config.YEARS) -> pd.DataFrame:
    api_key = os.getenv(config.USDA_ENV_KEY)
    if not api_key:
        raise EnvironmentError(
            f"Missing USDA API key. Set {config.USDA_ENV_KEY}=<your_key> in the environment."
        )

    rows: List[pd.DataFrame] = []
    for year in years:
        params = {
            "key": api_key,
            "commodity_desc": "WHEAT",
            "statisticcat_desc": "YIELD",
            "agg_level_desc": "COUNTY",
            "state_alpha": config.STATE_ALPHA,
            "year": str(year),
            "unit_desc": "BU / ACRE",
            "format": "JSON",
            "source_desc": "SURVEY",
        }
        resp = requests.get(config.USDA_API_URL, params=params, timeout=60)
        try:
            resp.raise_for_status()
        except requests.HTTPError as exc:
            # QuickStats returns 400 when no data is available for the given filter/year
            if resp.status_code == 400:
                logger.warning("No USDA yield data for %s (HTTP 400); skipping.", year)
                continue
            raise exc
        payload = resp.json()
        data = payload.get("data", [])
        if not data:
            logger.warning("No USDA yield data returned for year %s", year)
            continue
        df = pd.DataFrame(data)
        rows.append(df)
        logger.info("Fetched %d records for %s", len(df), year)

    if not rows:
        raise ValueError("No USDA data fetched; check API key or parameters.")

    df_all = pd.concat(rows, ignore_index=True)
    df_all["county_ansi"] = pd.to_numeric(df_all["county_ansi"], errors="coerce")
    df_all["state_fips_code"] = pd.to_numeric(df_all["state_fips_code"], errors="coerce").fillna(
        int(config.STATE_FIPS)
    )
    df_all = df_all.dropna(subset=["county_ansi", "state_fips_code"])
    df_all["county_ansi"] = df_all["county_ansi"].astype(int).astype(str).str.zfill(3)
    df_all["state_fips_code"] = df_all["state_fips_code"].astype(int).astype(str).str.zfill(2)
    df_all["geoid"] = df_all["state_fips_code"] + df_all["county_ansi"]
    df_all["year"] = df_all["year"].astype(int)
    df_all["yield_bu_acre"] = df_all["Value"].apply(_clean_value)

    df_all["geoid"] = df_all["geoid"].astype(str)

    cols = ["year", "geoid", "county_name", "yield_bu_acre"]
    cleaned = df_all[cols].sort_values(["year", "geoid"]).reset_index(drop=True)
    return cleaned


def save_usda_yield(output_path: Path = config.RAW_DATA_DIR / "usda_wheat_yield.csv") -> Path:
    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = fetch_usda_wheat_yield()
    df.to_csv(output_path, index=False)
    logger.info("Saved USDA wheat yield data to %s", output_path)
    return output_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    save_usda_yield()
