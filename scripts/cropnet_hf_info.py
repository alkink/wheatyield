import argparse
from datasets import load_dataset_builder, load_dataset


def parse_args():
    ap = argparse.ArgumentParser(description="Inspect CropNet HF dataset schema.")
    ap.add_argument("--dataset", default="CropNet/CropNet")
    ap.add_argument("--split", default="train")
    return ap.parse_args()


def main():
    args = parse_args()
    builder = load_dataset_builder(args.dataset)
    print("Splits:", builder.info.splits)
    print("Features:", builder.info.features)
    sample = load_dataset(args.dataset, split=f"{args.split}[:1]")
    print("Sample keys:", list(sample[0].keys()))
    print("Sample:", sample[0])


if __name__ == "__main__":
    main()
