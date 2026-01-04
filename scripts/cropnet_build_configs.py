import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import geopandas as gpd
import pandas as pd

from cropnet.utils.path_utils import get_state_abbr


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build CropNet JSON configs for Kansas.")
    ap.add_argument("--base-dir", type=Path, default=Path("data") / "cropnet")
    ap.add_argument("--counties", type=Path, default=Path("data") / "interim" / "kansas_counties.parquet")
    ap.add_argument("--years", type=str, default="2017,2018,2019,2020,2021,2022")
    ap.add_argument("--image-type", type=str, default="NDVI", help="AG, NDVI, or AG+NDVI")
    ap.add_argument("--crop-type", type=str, default="WinterWheat")
    ap.add_argument("--train-years", type=str, default="2017,2018,2019,2020")
    ap.add_argument("--val-years", type=str, default="2021")
    ap.add_argument("--test-years", type=str, default="2022")
    ap.add_argument("--output-dir", type=Path, default=Path("data") / "cropnet")
    ap.add_argument("--require-hrrr", action="store_true", help="Require HRRR CSVs to include sample")
    return ap.parse_args()


def _parse_list(value: str) -> List[str]:
    normalized = value.replace("+", ",")
    return [v.strip() for v in normalized.split(",") if v.strip()]


def _sentinel_paths(image_type: str, year: str, state_abbr: str, state_fips: str) -> List[str]:
    # CropNet files use Agriculture_*.h5 and Vegetation_*.h5 naming
    prefix = "Agriculture" if image_type == "AG" else "Vegetation"
    quarters = [
        ("01-01", "03-31"),
        ("04-01", "06-30"),
        ("07-01", "09-30"),
        ("10-01", "12-31"),
    ]
    rel_paths = []
    for start, end in quarters:
        name = f"{prefix}_{state_fips}_{state_abbr}_{year}-{start}_{year}-{end}.h5"
        rel_paths.append(f"Sentinel/data/{image_type}/{year}/{state_abbr}/{name}")
    return rel_paths


def _sentinel_paths_multi(image_types: List[str], year: str, state_abbr: str, state_fips: str) -> List[str]:
    rel_paths: List[str] = []
    for image_type in image_types:
        rel_paths.extend(_sentinel_paths(image_type, year, state_abbr, state_fips))
    return rel_paths


def _hrrr_paths(year: str, state_abbr: str, state_fips: str) -> List[str]:
    rel_paths = []
    for month in range(1, 13):
        month_str = str(month).zfill(2)
        name = f"HRRR_{state_fips}_{state_abbr}_{year}-{month_str}.csv"
        rel_paths.append(f"HRRR/data/{year}/{state_abbr}/{name}")
    return rel_paths


def _usda_path(crop_type: str, year: str) -> str:
    return f"USDA/data/{crop_type}/{year}/USDA_{crop_type}_County_{year}.csv"


def _exists(base_dir: Path, rel_paths: List[str]) -> bool:
    for rel in rel_paths:
        if not (base_dir / rel).exists():
            return False
    return True


def _load_usda_fips(base_dir: Path, crop_type: str, years: List[str]) -> Dict[str, set]:
    fips_by_year: Dict[str, set] = {}
    for year in years:
        path = base_dir / _usda_path(crop_type, year)
        if not path.exists():
            fips_by_year[year] = set()
            continue
        df = pd.read_csv(path)
        df["state_ansi"] = df["state_ansi"].astype(str).str.zfill(2)
        df["county_ansi"] = df["county_ansi"].astype(str).str.zfill(3)
        df["geoid"] = df["state_ansi"] + df["county_ansi"]
        if "YIELD, MEASURED IN BU / ACRE" in df.columns:
            df = df[df["YIELD, MEASURED IN BU / ACRE"].notna()]
        fips_by_year[year] = set(df["geoid"].astype(str).tolist())
    return fips_by_year


def _build_records(
    base_dir: Path,
    counties_path: Path,
    years: List[str],
    image_type: str,
    crop_type: str,
    require_hrrr: bool,
) -> Dict[str, List[dict]]:
    gdf = gpd.read_parquet(counties_path)
    usda_fips = _load_usda_fips(base_dir, crop_type, years)
    records_by_year = {year: [] for year in years}
    image_types = _parse_list(image_type)
    valid = {"AG", "NDVI"}
    for t in image_types:
        if t not in valid:
            raise ValueError(f"Invalid image type: {t}. Use AG, NDVI, or AG+NDVI.")

    for _, row in gdf.iterrows():
        fips = str(row["GEOID"]).zfill(5)
        state_fips = fips[:2]
        county_ansi = fips[2:]
        state_abbr = get_state_abbr(state_fips)

        for year in years:
            if fips not in usda_fips.get(year, set()):
                continue
            sentinel = _sentinel_paths_multi(image_types, year, state_abbr, state_fips)
            if not _exists(base_dir, sentinel):
                continue

            hrrr_paths = _hrrr_paths(year, state_abbr, state_fips)
            if require_hrrr and not _exists(base_dir, hrrr_paths):
                continue

            usda_rel = _usda_path(crop_type, year)
            if not (base_dir / usda_rel).exists():
                continue

            record = {
                "FIPS": fips,
                "year": year,
                "state_ansi": state_fips,
                "county_ansi": county_ansi,
                "data": {
                    "sentinel": sentinel,
                    "USDA": usda_rel,
                    "HRRR": {
                        "short_term": hrrr_paths,
                        "long_term": [hrrr_paths],
                    },
                },
            }
            records_by_year[year].append(record)

    return records_by_year


def _write_config(path: Path, records: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(records, f, indent=2)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    years = _parse_list(args.years)
    train_years = _parse_list(args.train_years)
    val_years = _parse_list(args.val_years)
    test_years = _parse_list(args.test_years)

    records_by_year = _build_records(
        base_dir=args.base_dir,
        counties_path=args.counties,
        years=years,
        image_type=args.image_type,
        crop_type=args.crop_type,
        require_hrrr=args.require_hrrr,
    )

    train_records = [r for y in train_years for r in records_by_year.get(y, [])]
    val_records = [r for y in val_years for r in records_by_year.get(y, [])]
    test_records = [r for y in test_years for r in records_by_year.get(y, [])]

    logging.info("Train records: %d", len(train_records))
    logging.info("Val records: %d", len(val_records))
    logging.info("Test records: %d", len(test_records))

    _write_config(args.output_dir / "ks_train.json", train_records)
    _write_config(args.output_dir / "ks_val.json", val_records)
    _write_config(args.output_dir / "ks_test.json", test_records)


if __name__ == "__main__":
    main()
