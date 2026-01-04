import argparse
import logging
import shutil
from pathlib import Path
from typing import List

from huggingface_hub import HfApi, hf_hub_download


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Download CropNet HRRR computed CSVs for a state from HF repo."
    )
    ap.add_argument("--base-dir", type=Path, default=Path("data") / "cropnet")
    ap.add_argument("--state", type=str, default="KS", help="State abbreviation, e.g., KS")
    ap.add_argument("--years", type=str, default="2017,2018,2019,2020,2021,2022")
    ap.add_argument("--repo", type=str, default="CropNet/CropNet")
    return ap.parse_args()


def _parse_list(value: str) -> List[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _map_dest(filename: str, base_dir: Path) -> Path:
    if "WRF-HRRR Computed Dataset/data/" in filename:
        rel = filename.split("WRF-HRRR Computed Dataset/data/")[1]
        return base_dir / "HRRR" / "data" / rel
    if "HRRR/data/" in filename:
        rel = filename.split("HRRR/data/")[1]
        return base_dir / "HRRR" / "data" / rel
    raise ValueError(f"Unexpected HRRR path: {filename}")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    years = _parse_list(args.years)
    state = args.state.upper()

    api = HfApi()
    all_files = api.list_repo_files(args.repo, repo_type="dataset")

    targets = []
    for year in years:
        for f in all_files:
            if not f.endswith(".csv"):
                continue
            if state not in f:
                continue
            if year not in f:
                continue
            if "WRF-HRRR" in f or "HRRR/data/" in f:
                targets.append(f)

    targets = sorted(set(targets))
    if not targets:
        raise FileNotFoundError("No matching HRRR CSV files found in HF repo.")

    logging.info("Downloading %d HRRR files from HF", len(targets))
    for filename in targets:
        local_path = hf_hub_download(repo_id=args.repo, repo_type="dataset", filename=filename)
        dest = _map_dest(filename, args.base_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, dest)

    logging.info("Done.")


if __name__ == "__main__":
    main()
