import argparse
import logging
from pathlib import Path

import pandas as pd

from src import config


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build CropNet USDA CSVs from QuickStats yield data."
    )
    ap.add_argument(
        "--input",
        type=Path,
        default=config.RAW_DATA_DIR / "usda_wheat_yield.csv",
        help="QuickStats yield CSV",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "cropnet" / "USDA" / "data" / "WinterWheat",
    )
    ap.add_argument("--years", type=str, default="2017,2018,2019,2020,2021,2022")
    return ap.parse_args()


def _parse_list(value: str):
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    years = _parse_list(args.years)

    if not args.input.exists():
        raise FileNotFoundError(f"Missing QuickStats file: {args.input}")

    df = pd.read_csv(args.input)
    df["geoid"] = df["geoid"].astype(str).str.zfill(5)
    df["state_ansi"] = df["geoid"].str.slice(0, 2)
    df["county_ansi"] = df["geoid"].str.slice(2, 5)
    df["year"] = df["year"].astype(int)

    df = df[df["year"].isin(years)].copy()
    df = df[df["state_ansi"] == config.STATE_FIPS]

    # Build CropNet USDA schema; production filled with yield (not used for training)
    out = pd.DataFrame(
        {
            "commodity_desc": "WHEAT",
            "reference_period_desc": "YEAR",
            "year": df["year"],
            "state_ansi": df["state_ansi"],
            "state_name": "KANSAS",
            "county_ansi": df["county_ansi"],
            "county_name": df["county_name"],
            "asd_code": "",
            "asd_desc": "",
            "domain_desc": "TOTAL",
            "source_desc": "SURVEY",
            "agg_level_desc": "COUNTY",
            "PRODUCTION, MEASURED IN BU": df["yield_bu_acre"],
            "YIELD, MEASURED IN BU / ACRE": df["yield_bu_acre"],
        }
    )

    for year in years:
        year_df = out[out["year"] == year].copy()
        year_dir = args.output_dir / str(year)
        year_dir.mkdir(parents=True, exist_ok=True)
        path = year_dir / f"USDA_WinterWheat_County_{year}.csv"
        year_df.to_csv(path, index=False)
        logging.info("Wrote %s (%d rows)", path, len(year_df))


if __name__ == "__main__":
    main()
