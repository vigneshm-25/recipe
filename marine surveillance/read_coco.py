import json
from pathlib import Path

from config import TRAIN_JSON, TEST_JSON


def load_coco(json_path: Path):
    """
    Load a COCO annotation file.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def print_dataset_info(name: str, coco: dict):
    """
    Print basic information about a COCO dataset.
    """

    print("=" * 60)
    print(f"{name}")
    print("=" * 60)

    print(f"Images      : {len(coco['images'])}")
    print(f"Annotations : {len(coco['annotations'])}")
    print(f"Categories  : {len(coco['categories'])}")

    print("\nClass Names:")

    for category in coco["categories"]:
        print(f"  ID {category['id']} -> {category['name']}")

    print()


def main():

    print("Loading COCO annotations...\n")

    train_coco = load_coco(TRAIN_JSON)
    test_coco = load_coco(TEST_JSON)

    print_dataset_info("TRAIN DATASET", train_coco)
    print_dataset_info("TEST DATASET", test_coco)


if __name__ == "__main__":
    main()