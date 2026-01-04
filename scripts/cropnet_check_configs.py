import argparse
import json
from pathlib import Path


def parse_args():
    ap = argparse.ArgumentParser(description="Quick sanity check for CropNet JSON configs.")
    ap.add_argument("--base-dir", type=Path, default=Path("data") / "cropnet")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=5)
    return ap.parse_args()


def main():
    args = parse_args()
    data = json.load(open(args.config))
    print("Records:", len(data))
    missing = 0
    for obj in data[: args.limit]:
        fips = obj["FIPS"]
        year = obj["year"]
        sentinel = obj["data"]["sentinel"]
        usda = obj["data"]["USDA"]
        hrrr = obj["data"]["HRRR"]["short_term"]

        for rel in sentinel + [usda] + hrrr:
            path = args.base_dir / rel
            if not path.exists():
                print("Missing:", fips, year, path)
                missing += 1
                break
    print("Missing in first", args.limit, "records:", missing)


if __name__ == "__main__":
    main()
