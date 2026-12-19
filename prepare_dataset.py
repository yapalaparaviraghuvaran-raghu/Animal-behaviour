
import csv
import random
import shutil
from pathlib import Path
from collections import defaultdict

# Original dataset
SOURCE = Path("dataset")

# Output dataset
OUTPUT = Path("processed_dataset")

CLASSES = [
    "Eating",
    "Walking",
    "Resting",
    "Aggressive",
    "Attacking",
]

random.seed(42)


def load_single_label_images(split):
    folder = SOURCE / split
    csv_path = folder / "_classes.csv"

    groups = defaultdict(list)

    with csv_path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            active = [
                label for label in CLASSES
                if row.get(label, "0").strip() == "1"
            ]

            # Keep only images with exactly one target label
            if len(active) != 1:
                continue

            image_path = folder / row["filename"]

            if image_path.is_file():
                groups[active[0]].append(image_path)

    return groups


def main():
    # Start with a clean output directory
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)

    OUTPUT.mkdir(parents=True)

    groups_by_split = {}

    for split in ["train", "valid", "test"]:
        groups_by_split[split] = load_single_label_images(split)

    # Balance training only; leave validation and test unchanged
    train_groups = groups_by_split["train"]
    min_count = min(
        len(train_groups[label]) for label in CLASSES
    )

    print("Balanced training images per class:", min_count)

    for split in ["train", "valid", "test"]:
        split_output = OUTPUT / split
        split_output.mkdir(parents=True, exist_ok=True)

        groups = groups_by_split[split]
        rows = []

        for label in CLASSES:
            images = groups[label].copy()

            if split == "train":
                random.shuffle(images)
                images = images[:min_count]

            for image_path in images:
                shutil.copy2(
                    image_path,
                    split_output / image_path.name
                )
                rows.append({
                    "filename": image_path.name,
                    "label": label,
                })

        with (split_output / "labels.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=["filename", "label"]
            )
            writer.writeheader()
            writer.writerows(rows)

        print(f"\n{split.upper()}: {len(rows)} images")

        for label in CLASSES:
            count = sum(row["label"] == label for row in rows)
            print(f"  {label}: {count}")

    print("\nPreprocessing complete!")


if __name__ == "__main__":
    main()