import argparse
import logging

from src.data.download_boundaries import download_county_boundaries
from src.data.download_usda_yield import save_usda_yield
from src.data.download_era5 import download_era5_monthly
from src.data.download_sentinel import build_ndvi_features
from src.features.aggregate_era5 import aggregate_era5_to_counties
from src.features.build_features import build_feature_table
from src.models.train import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end pipeline for Kansas county-level wheat yield prediction."
    )
    parser.add_argument("--skip-usda", action="store_true", help="Skip USDA QuickStats download")
    parser.add_argument("--skip-era5", action="store_true", help="Skip ERA5 download")
    parser.add_argument("--skip-sentinel", action="store_true", help="Skip Sentinel-2 NDVI generation")
    parser.add_argument("--model", choices=["rf", "gbr"], default="rf", help="Model type to train")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO)

    download_county_boundaries()

    if not args.skip_usda:
        save_usda_yield()
    if not args.skip_era5:
        download_era5_monthly()
    aggregate_era5_to_counties()

    if not args.skip_sentinel:
        build_ndvi_features()

    build_feature_table(require_ndvi=not args.skip_sentinel)
    metrics, feature_importance = train_model(model_type=args.model)
    logging.info("Pipeline finished. Metrics: %s", metrics)
    if feature_importance:
        top = sorted(feature_importance.items(), key=lambda kv: kv[1], reverse=True)[:10]
        logging.info("Top feature importances: %s", top)


if __name__ == "__main__":
    main()
