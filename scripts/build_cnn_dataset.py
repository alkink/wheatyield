import logging

from src.features.build_patches import build_cnn_dataset


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    build_cnn_dataset()


if __name__ == "__main__":
    main()
