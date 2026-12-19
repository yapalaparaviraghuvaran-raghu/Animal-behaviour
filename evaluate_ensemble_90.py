import csv
import json
from itertools import combinations
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


ROOT = Path("processed_dataset")
OUTPUT = Path("outputs/ensemble_90")
CLASSES = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]
CLASS_TO_ID = {name: index for index, name in enumerate(CLASSES)}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16

CHECKPOINTS = {
    "convnext_original": (
        Path("outputs/convnext_tiny/best_model.pth"),
        "convnext_tiny",
    ),
    "convnext_finetune_v2": (
        Path("outputs/convnext_tiny_finetune_v2/best_model.pth"),
        "convnext_tiny",
    ),
    "convnext_improved": (
        Path("outputs/convnext_improved/best_model.pth"),
        "convnext_tiny",
    ),
    "resnet50": (
        Path("outputs/resnet50_fast/best_model.pth"),
        "resnet50",
    ),
    "convnext_90_attempt": (
        Path("outputs/convnext_90_attempt/best_model.pth"),
        "convnext_tiny",
    ),
}

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])


class AnimalDataset(Dataset):
    def __init__(self, split):
        self.folder = ROOT / split
        labels_path = self.folder / "labels.csv"
        with labels_path.open(encoding="utf-8-sig", newline="") as file:
            self.rows = list(csv.DictReader(file))
        if not self.rows:
            raise ValueError(f"No labeled images found in {labels_path}")

        for row in self.rows:
            row["label"] = row["label"].strip()
            if row["label"] not in CLASS_TO_ID:
                raise ValueError(f"Unknown class {row['label']!r} in {labels_path}")
            image_path = self.folder / row["filename"]
            if not image_path.is_file():
                raise FileNotFoundError(f"Image listed in labels.csv is missing: {image_path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.folder / row["filename"]) as image:
            tensor = TRANSFORM(image.convert("RGB"))
        return tensor, CLASS_TO_ID[row["label"]], row["filename"]


def build_model(architecture):
    if architecture == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
        model.classifier[2] = nn.Linear(
            model.classifier[2].in_features, len(CLASSES)
        )
    elif architecture == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")
    return model


@torch.inference_mode()
def predict(model, loader):
    probabilities = []
    labels = []
    filenames = []
    for images, batch_labels, batch_filenames in loader:
        images = images.to(DEVICE)
        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=DEVICE.type == "cuda",
        ):
            logits = model(images)
            flipped_logits = model(torch.flip(images, dims=[3]))

        probabilities.append(torch.stack([
            torch.softmax(logits.float(), dim=1).cpu(),
            torch.softmax(flipped_logits.float(), dim=1).cpu(),
        ]))
        labels.extend(batch_labels.tolist())
        filenames.extend(batch_filenames)

    return torch.cat(probabilities, dim=1), labels, filenames


def score(probabilities, labels):
    predictions = probabilities.argmax(dim=1).tolist()
    return accuracy_score(labels, predictions), predictions


def make_candidates(probabilities, labels, class_prior_ratio):
    candidates = {}
    model_names = list(probabilities)

    for name in model_names:
        standard = probabilities[name][0]
        flipped = probabilities[name][1]
        candidates[f"{name}:standard"] = standard
        candidates[f"{name}:flip_tta"] = (standard + flipped) / 2

    # Compare simple probability averages; include the full independent-model
    # ensemble and pairwise ensembles with the primary ConvNeXt checkpoint.
    for left, right in combinations(model_names, 2):
        candidates[f"ensemble:{left}+{right}"] = (
            candidates[f"{left}:flip_tta"] + candidates[f"{right}:flip_tta"]
        ) / 2

    primary = candidates["convnext_original:flip_tta"]
    for name in model_names[1:]:
        secondary = candidates[f"{name}:flip_tta"]
        for primary_weight in (0.25, 0.5, 0.75):
            candidates[
                f"weighted:convnext_original={primary_weight:.2f}+{name}"
            ] = primary_weight * primary + (1 - primary_weight) * secondary

    candidates["ensemble:all_flip_tta"] = torch.stack(
        [candidates[f"{name}:flip_tta"] for name in model_names]
    ).mean(dim=0)

    base_candidates = list(candidates.items())
    for name, candidate in base_candidates:
        candidates[f"prior_adjusted:{name}"] = candidate * class_prior_ratio

    scores = {
        name: score(candidate, labels)[0]
        for name, candidate in candidates.items()
    }
    return candidates, scores


def main():
    for checkpoint, _ in CHECKPOINTS.values():
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    validation_loader = DataLoader(
        AnimalDataset("valid"), batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )
    print(f"Device: {DEVICE} | Validation images: {len(validation_loader.dataset)}")

    validation_probabilities = {}
    validation_labels = None
    validation_filenames = None
    for name, (checkpoint, architecture) in CHECKPOINTS.items():
        print(f"Predicting validation set with {name}...")
        model = build_model(architecture)
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        model.to(DEVICE).eval()
        probs, labels, filenames = predict(model, validation_loader)
        if validation_labels is None:
            validation_labels = labels
            validation_filenames = filenames
        elif labels != validation_labels or filenames != validation_filenames:
            raise RuntimeError("Validation data order differs between model runs.")
        validation_probabilities[name] = probs
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    train_dataset = AnimalDataset("train")
    valid_prior = torch.bincount(
        torch.tensor(validation_labels), minlength=len(CLASSES)
    ).float()
    valid_prior /= valid_prior.sum()
    train_prior = torch.bincount(
        torch.tensor([CLASS_TO_ID[row["label"].strip()] for row in train_dataset.rows]),
        minlength=len(CLASSES),
    ).float()
    train_prior /= train_prior.sum()
    class_prior_ratio = valid_prior / train_prior

    candidates, validation_scores = make_candidates(
        validation_probabilities,
        validation_labels,
        class_prior_ratio.unsqueeze(0),
    )
    selected_name = max(validation_scores, key=validation_scores.get)
    baseline_name = "convnext_original:standard"
    print(f"Baseline validation accuracy: {validation_scores[baseline_name]:.2%}")
    print(
        f"Selected using validation only: {selected_name} "
        f"({validation_scores[selected_name]:.2%})"
    )
    with (OUTPUT / "validation_candidate_scores.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            {
                "selected_candidate": selected_name,
                "validation_images": len(validation_labels),
                "candidate_accuracy": validation_scores,
            },
            file,
            indent=2,
        )

    del validation_probabilities, candidates
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    test_loader = DataLoader(
        AnimalDataset("test"), batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )
    test_probabilities = {}
    test_labels = None
    test_filenames = None
    for name, (checkpoint, architecture) in CHECKPOINTS.items():
        print(f"Predicting held-out test set with {name}...")
        model = build_model(architecture)
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        model.to(DEVICE).eval()
        probs, labels, filenames = predict(model, test_loader)
        if test_labels is None:
            test_labels = labels
            test_filenames = filenames
        elif labels != test_labels or filenames != test_filenames:
            raise RuntimeError("Test data order differs between model runs.")
        test_probabilities[name] = probs
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    primary = {
        name: (probs[0] + probs[1]) / 2
        for name, probs in test_probabilities.items()
    }
    if selected_name.startswith("prior_adjusted:"):
        base_name = selected_name.removeprefix("prior_adjusted:")
        if base_name.endswith(":standard"):
            selected_probabilities = test_probabilities[
                base_name.removesuffix(":standard")
            ][0]
        elif base_name.endswith(":flip_tta"):
            selected_probabilities = primary[
                base_name.removesuffix(":flip_tta")
            ]
        elif base_name == "ensemble:all_flip_tta":
            selected_probabilities = torch.stack(list(primary.values())).mean(dim=0)
        elif base_name.startswith("ensemble:"):
            left, right = base_name.removeprefix("ensemble:").split("+")
            selected_probabilities = (primary[left] + primary[right]) / 2
        elif base_name.startswith("weighted:"):
            details = base_name.removeprefix("weighted:")
            left, remainder = details.split("+", 1)
            left_name, weight = left.split("=")
            right_name = remainder
            weight = float(weight)
            selected_probabilities = (
                weight * primary[left_name] + (1 - weight) * primary[right_name]
            )
        else:
            raise RuntimeError(f"Unknown prior-adjusted candidate: {base_name}")
        selected_probabilities = selected_probabilities * class_prior_ratio.unsqueeze(0)
    elif selected_name.endswith(":standard"):
        selected_probabilities = test_probabilities[
            selected_name.removesuffix(":standard")
        ][0]
    elif selected_name.endswith(":flip_tta"):
        selected_probabilities = primary[
            selected_name.removesuffix(":flip_tta")
        ]
    elif selected_name == "ensemble:all_flip_tta":
        selected_probabilities = torch.stack(list(primary.values())).mean(dim=0)
    elif selected_name.startswith("ensemble:"):
        left, right = selected_name.removeprefix("ensemble:").split("+")
        selected_probabilities = (primary[left] + primary[right]) / 2
    elif selected_name.startswith("weighted:"):
        details = selected_name.removeprefix("weighted:")
        left, remainder = details.split("+", 1)
        left_name, weight = left.split("=")
        right_name = remainder
        weight = float(weight)
        selected_probabilities = (
            weight * primary[left_name] + (1 - weight) * primary[right_name]
        )
    else:
        raise RuntimeError(f"Unknown selected candidate: {selected_name}")

    accuracy, predictions = score(selected_probabilities, test_labels)
    correct = sum(prediction == label for prediction, label in zip(predictions, test_labels))
    report = classification_report(
        test_labels,
        predictions,
        labels=range(len(CLASSES)),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    result = {
        "selected_candidate": selected_name,
        "selection_split": "validation",
        "validation_accuracy": validation_scores[selected_name],
        "validation_class_prior": valid_prior.tolist(),
        "training_class_prior": train_prior.tolist(),
        "test_accuracy": accuracy,
        "correct": correct,
        "test_samples": len(test_labels),
        "required_correct_for_90_percent": 235,
        "meets_90_percent": correct >= 235,
        "reported_baseline_correct": 232,
        "correct_predictions_above_reported_baseline": correct - 232,
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            test_labels, predictions, labels=range(len(CLASSES))
        ).tolist(),
    }
    with (OUTPUT / "final_evaluation.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    with (OUTPUT / "test_predictions.json").open("w", encoding="utf-8") as file:
        json.dump([
            {
                "filename": filename,
                "true": CLASSES[actual],
                "predicted": CLASSES[predicted],
            }
            for filename, actual, predicted in zip(
                test_filenames, test_labels, predictions
            )
        ], file, indent=2)

    pd.DataFrame([
        {"class": name, **metrics}
        for name, metrics in report.items()
        if isinstance(metrics, dict)
    ]).to_csv(OUTPUT / "classification_report.csv", index=False)

    matrix = result["confusion_matrix"]
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(
        title=f"Selected ensemble test confusion matrix ({correct}/{len(test_labels)})",
        xlabel="Predicted",
        ylabel="Actual",
    )
    axis.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
    axis.set_yticks(range(len(CLASSES)), CLASSES)
    for row in range(len(CLASSES)):
        for column in range(len(CLASSES)):
            axis.text(column, row, str(matrix[row][column]), ha="center", va="center")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(OUTPUT / "test_confusion_matrix.png", dpi=160)
    plt.close(figure)

    print(
        f"Final held-out test result: {correct}/{len(test_labels)} "
        f"({accuracy:.2%})"
    )
    print(f"Meets 90% target (at least 235 correct): {correct >= 235}")
    print(f"Results saved in: {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
