import argparse
import logging
import shutil
from pathlib import Path
from typing import List

from huggingface_hub import HfApi, hf_hub_download


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Download CropNet Sentinel-2 AG/NDVI files for a state from HF repo."
    )
    ap.add_argument("--base-dir", type=Path, default=Path("data") / "cropnet")
    ap.add_argument("--state", type=str, default="KS", help="State abbreviation, e.g., KS")
    ap.add_argument("--years", type=str, default="2017,2018,2019,2020,2021,2022")
    ap.add_argument("--image-type", type=str, choices=["AG", "NDVI", "BOTH"], default="BOTH")
    ap.add_argument("--repo", type=str, default="CropNet/CropNet")
    return ap.parse_args()


def _parse_list(value: str) -> List[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _download_files(files: List[str], base_dir: Path) -> None:
    for filename in files:
        local_path = hf_hub_download(repo_id="CropNet/CropNet", repo_type="dataset", filename=filename)
        # Map HF path to CropNet local layout
        rel = filename.split("Sentinel-2 Imagery/data/")[1]
        dest = base_dir / "Sentinel" / "data" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, dest)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    years = _parse_list(args.years)
    state = args.state.upper()

    api = HfApi()
    all_files = api.list_repo_files(args.repo, repo_type="dataset")

    targets = []
    types = ["AG", "NDVI"] if args.image_type == "BOTH" else [args.image_type]
    for img_type in types:
        for year in years:
            prefix = f"Sentinel-2 Imagery/data/{img_type}/{year}/{state}/"
            targets.extend([f for f in all_files if f.startswith(prefix)])

    if not targets:
        raise FileNotFoundError("No matching Sentinel-2 files found in HF repo.")

    logging.info("Downloading %d files from HF to %s", len(targets), args.base_dir)
    _download_files(targets, args.base_dir)
    logging.info("Done.")


if __name__ == "__main__":
    main()
