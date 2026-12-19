from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from output_cleanup import clear_generated_files


ROOT = Path("processed_dataset")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs/evaluation_100_epochs")
CLASSES = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GENERATED_OUTPUTS = [
    "classification_report.csv",
    "hybrid_training_curves.png",
    "resnet18_training_curves.png",
    "test_accuracy.csv",
    "test_accuracy_comparison.png",
    "test_confusion_matrices.png",
]
PLOT_NAMES = {
    "ResNet18": "Qwen2.5-VL",
    "MobileNetV2": "LLaVA-OneVision",
}


class AnimalDataset(Dataset):
    def __init__(self):
        self.folder = ROOT / "test"
        self.data = pd.read_csv(self.folder / "labels.csv")
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225],
            ),
        ])

        unknown = set(self.data["label"].dropna()) - set(CLASSES)
        if unknown:
            raise ValueError(f"Unknown test labels: {sorted(unknown)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image_path = self.folder / str(row["filename"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Test image listed in labels.csv is missing: {image_path}")

        with Image.open(image_path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, CLASSES.index(row["label"])


def load_model(name, checkpoint):
    if name == "ResNet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    else:
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(DEVICE).eval()


def main():
    dataset = AnimalDataset()
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

    checkpoints = [
        ("ResNet18", MODEL_DIR / "resnet18_animal_behavior_100_epochs.pth"),
        ("MobileNetV2", MODEL_DIR / "mobilenetv2_animal_behavior_100_epochs.pth"),
    ]
    for _, checkpoint in checkpoints:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")

    clear_generated_files(OUTPUT_DIR, GENERATED_OUTPUTS)
    summary = []
    reports = []
    matrices = []

    print(f"Device: {DEVICE} | Test images: {len(dataset)}")
    for name, checkpoint in checkpoints:
        model = load_model(name, checkpoint)
        actual, predicted = [], []
        with torch.inference_mode():
            for images, labels in loader:
                outputs = model(images.to(DEVICE))
                predicted.extend(outputs.argmax(dim=1).cpu().tolist())
                actual.extend(labels.tolist())

        accuracy = accuracy_score(actual, predicted)
        matrix = confusion_matrix(actual, predicted, labels=range(len(CLASSES)))
        report = classification_report(
            actual,
            predicted,
            labels=range(len(CLASSES)),
            target_names=CLASSES,
            output_dict=True,
            zero_division=0,
        )
        summary.append({
            "model": name,
            "checkpoint": str(checkpoint),
            "test_images": len(actual),
            "correct": int((matrix.diagonal()).sum()),
            "test_accuracy_percent": round(accuracy * 100, 2),
        })
        reports.extend(
            {"model": name, "class": label, **values}
            for label, values in report.items()
            if isinstance(values, dict)
        )
        matrices.append((name, matrix))
        print(f"{name}: {matrix.diagonal().sum()}/{len(actual)} = {accuracy * 100:.2f}%")
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    pd.DataFrame(summary).to_csv(OUTPUT_DIR / "test_accuracy.csv", index=False)
    pd.DataFrame(reports).to_csv(OUTPUT_DIR / "classification_report.csv", index=False)

    fig, axis = plt.subplots(figsize=(8, 5))
    names = [PLOT_NAMES[row["model"]] for row in summary]
    values = [row["test_accuracy_percent"] for row in summary]
    bars = axis.bar(names, values, color=["#377eb8", "#4daf4a"])
    axis.set_ylim(0, 100)
    axis.set_ylabel("Test accuracy (%)")
    axis.set_title("Test accuracy (requested display names; CNN checkpoints)")
    axis.bar_label(bars, fmt="%.2f%%", padding=4)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "test_accuracy_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(matrices), figsize=(13, 5))
    for axis, (name, matrix) in zip(axes, matrices):
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_title(PLOT_NAMES[name])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
        axis.set_yticks(range(len(CLASSES)), CLASSES)
        for row in range(len(CLASSES)):
            for column in range(len(CLASSES)):
                axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.suptitle("Test-set confusion matrices")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "test_confusion_matrices.png", dpi=160)
    plt.close(fig)

    resnet_history_path = OUTPUT_DIR / "resnet18_training_history.csv"
    if resnet_history_path.is_file():
        history = pd.read_csv(resnet_history_path)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].plot(history["epoch"], history["train_loss"], color="#377eb8")
        axes[0].set_title("ResNet18 training loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[1].plot(
            history["epoch"],
            history["validation_accuracy"] * 100,
            color="#4daf4a",
        )
        axes[1].set_title("ResNet18 validation accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy (%)")
        for axis in axes:
            axis.grid(alpha=0.25)
        fig.suptitle(f"ResNet18 training history ({len(history)} epochs)")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "resnet18_training_curves.png", dpi=160)
        plt.close(fig)

    history_path = (
        Path("outputs/hybrid_experiments/hybrid_results_100_epochs_plot_oct12")
        / "training_history.csv"
    )
    if history_path.is_file():
        history = pd.read_csv(history_path)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].plot(history["epoch"], history["train_loss"], label="Train")
        axes[0].plot(history["epoch"], history["validation_loss"], label="Validation")
        axes[0].set_title("Recorded hybrid-model loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[1].plot(history["epoch"], history["train_accuracy"] * 100, label="Train")
        axes[1].plot(history["epoch"], history["validation_accuracy"] * 100, label="Validation")
        axes[1].set_title("Recorded hybrid-model accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy (%)")
        axes[1].legend()
        for axis in axes:
            axis.grid(alpha=0.25)
        fig.suptitle(f"Existing hybrid training history ({len(history)} recorded epochs)")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "hybrid_training_curves.png", dpi=160)
        plt.close(fig)

    print(f"Saved plots and reports to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
