import argparse
import logging
from pathlib import Path
from typing import List

from cropnet.data_downloader import DataDownloader

from src.data.cropnet_utils import get_kansas_fips


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Download CropNet data for Kansas.")
    ap.add_argument("--base-dir", type=Path, default=Path("data") / "cropnet")
    ap.add_argument("--crop-type", type=str, default="WinterWheat")
    ap.add_argument("--years", type=str, default="2017,2018,2019,2020,2021,2022,2023")
    ap.add_argument("--image-type", type=str, choices=["AG", "NDVI", "BOTH"], default="BOTH")
    ap.add_argument("--fips", type=str, default="", help="Comma-separated FIPS list; default=Kansas")
    ap.add_argument("--num-workers", type=int, default=4, help="Downloader thread count")
    ap.add_argument(
        "--sentinel-serial",
        action="store_true",
        help="Use single-thread Sentinel-2 download to avoid HDF5 segfaults",
    )
    ap.add_argument("--skip-usda", action="store_true", help="Skip USDA download")
    ap.add_argument("--skip-sentinel", action="store_true", help="Skip Sentinel-2 download")
    ap.add_argument("--skip-hrrr", action="store_true", help="Skip HRRR download")
    return ap.parse_args()


def _parse_list(value: str) -> List[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _normalize_crop_type(value: str) -> str:
    cleaned = value.replace(" ", "").replace("-", "").lower()
    mapping = {
        "corn": "Corn",
        "cotton": "Cotton",
        "winterwheat": "WinterWheat",
        "soybean": "Soybean",
        "barley": "Barley",
    }
    if cleaned not in mapping:
        raise ValueError("crop-type must be one of: Corn, Cotton, WinterWheat, Soybean, Barley")
    return mapping[cleaned]


def _supported_usda_years() -> List[str]:
    # CropNet USDA IDs are available through 2022 in the packaged downloader
    return [str(y) for y in range(2016, 2023)]


def _patch_sentinel_serial() -> None:
    from cropnet.utils import download_sentinel as ds
    import numpy as np
    import h5py
    import PIL

    def viz_serial(client_id, client_secret, state, county, curr_date, target_dir, h5_file_name, img_type):
        oauth, token = ds.get_token(client_id, client_secret)
        evalscript = ds.build_evalscript(img_type)
        geometry_grids = ds.build_geometry_grids(state, county)

        url_request = "https://services.sentinel-hub.com/api/v1/process"
        headers_request = {"Authorization": f"Bearer {token['access_token']}"}

        img_array = [None] * len(geometry_grids)
        for idx, grid in enumerate(geometry_grids):
            img_np, grid_idx = ds.build_request_oauth(
                oauth,
                url_request,
                headers_request,
                ds.build_request_json(evalscript, grid["geometry"], curr_date),
                idx,
            )
            rgba_image = PIL.Image.fromarray(img_np)
            rgb_image = rgba_image.convert("RGB")
            img_array[grid_idx] = np.array(rgb_image)

        hf = h5py.File(target_dir + "/" + h5_file_name, "a")
        fips = state + county
        grp = hf.create_group(fips) if fips not in hf.keys() else hf[fips]
        subgrp = grp.create_group(curr_date) if curr_date not in grp.keys() else grp[curr_date]

        subgrp.create_dataset("data", data=img_array)
        subgrp.create_dataset("state", data=ds.get_state_name(state), shape=1)
        subgrp.create_dataset("county", data=ds.get_county_name(state, county).upper(), shape=1)
        subgrp.create_dataset("coordinates", data=ds.get_grid_boundaries(str(fips[0:2]), str(fips[2:])))
        hf.close()

    ds.viz = viz_serial


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()

    years = _parse_list(args.years)
    if args.fips:
        fips_codes = _parse_list(args.fips)
    else:
        fips_codes = get_kansas_fips()

    crop_type = _normalize_crop_type(args.crop_type)
    usda_years = [y for y in years if y in _supported_usda_years()]
    missing_years = sorted(set(years) - set(usda_years))
    if missing_years:
        logging.warning(
            "USDA CropNet data not available for years: %s; skipping for USDA.",
            missing_years,
        )

    if args.sentinel_serial:
        _patch_sentinel_serial()

    downloader = DataDownloader(target_dir=str(args.base_dir), num_workers=args.num_workers)
    if not args.skip_usda:
        logging.info("Downloading USDA data for %s (%s)", crop_type, usda_years)
        downloader.download_USDA(crop_type, fips_codes=fips_codes, years=usda_years)

    if not args.skip_sentinel:
        if args.image_type in ("AG", "BOTH"):
            logging.info("Downloading Sentinel-2 AG imagery")
            downloader.download_Sentinel2(fips_codes=fips_codes, years=years, image_type="AG")
        if args.image_type in ("NDVI", "BOTH"):
            logging.info("Downloading Sentinel-2 NDVI imagery")
            downloader.download_Sentinel2(fips_codes=fips_codes, years=years, image_type="NDVI")

    if not args.skip_hrrr:
        logging.info("Downloading HRRR weather data")
        downloader.download_HRRR(fips_codes=fips_codes, years=years)


if __name__ == "__main__":
    main()
