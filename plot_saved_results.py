
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

BASE = Path("outputs/convnext_tiny")
V2 = Path("outputs/convnext_tiny_finetune_v2")
OUT = BASE / "plots"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]


def load_json(path):
    if not path.exists():
        print("File not found, skipping:", path)
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def save_plot(filename):
    path = OUT / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", path.resolve())


# 1. Training loss and validation accuracy
history = load_json(BASE / "history.json")

if isinstance(history, list) and history:
    epochs = [r.get("epoch", i + 1) for i, r in enumerate(history)]

    losses = [r.get("train_loss") for r in history]
    if any(v is not None for v in losses):
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, losses, marker="o", label="Training loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("ConvNeXt-Tiny Training Loss")
        plt.grid(True, alpha=0.3)
        plt.legend()
        save_plot("01_training_loss.png")

    val_acc = [r.get("validation_accuracy") for r in history]
    if any(v is not None for v in val_acc):
        plt.figure(figsize=(8, 5))
        plt.plot(
            epochs, [v * 100 if v is not None else np.nan for v in val_acc],
            marker="o", label="Validation accuracy"
        )
        plt.axhline(90, linestyle="--", label="90% target")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.title("ConvNeXt-Tiny Validation Accuracy")
        plt.grid(True, alpha=0.3)
        plt.legend()
        save_plot("02_validation_accuracy.png")


# 2. Original model test predictions and confusion matrix
predictions = load_json(BASE / "final_test_predictions.json")
if predictions is None:
    predictions = load_json(BASE / "test_predictions.json")

if isinstance(predictions, list) and predictions:
    y_true = [r["true"] for r in predictions]
    y_pred = [r["predicted"] for r in predictions]

    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=CLASSES
    )
    fig, ax = plt.subplots(figsize=(9, 7))
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("Original ConvNeXt-Tiny — Test Confusion Matrix")
    plt.xticks(rotation=30, ha="right")
    save_plot("03_test_confusion_matrix.png")

    report = classification_report(
        y_true, y_pred, labels=CLASSES,
        output_dict=True, zero_division=0
    )

    # Per-class precision, recall and F1-score
    x = np.arange(len(CLASSES))
    width = 0.25
    plt.figure(figsize=(10, 6))
    for i, metric in enumerate(["precision", "recall", "f1-score"]):
        values = [report[c][metric] for c in CLASSES]
        plt.bar(x + (i - 1) * width, values, width, label=metric.title())

    plt.xticks(x, CLASSES, rotation=20, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Original ConvNeXt-Tiny — Per-Class Test Metrics")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    save_plot("04_per_class_metrics.png")

    # Save classification report as CSV
    with (OUT / "classification_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["Class", "Precision", "Recall", "F1-score", "Support"])
        for c in CLASSES:
            row = report[c]
            writer.writerow([
                c, row["precision"], row["recall"],
                row["f1-score"], row["support"]
            ])
    print("Saved:", (OUT / "classification_metrics.csv").resolve())

    actual_accuracy = sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)
    original_correct = sum(a == b for a, b in zip(y_true, y_pred))
    print(
        f"\nOriginal test accuracy from predictions: "
        f"{actual_accuracy:.2%} ({original_correct}/{len(y_true)})"
    )
else:
    actual_accuracy = 232 / 261
    print("Prediction records unavailable; using recorded baseline 88.89%.")

# 3. Compare original and fine-tuned v2 test accuracy
v2_result = load_json(V2 / "final_evaluation.json")
comparison = [("Original ConvNeXt-Tiny", 88.89)]

if isinstance(v2_result, dict) and "test_accuracy" in v2_result:
    v2_acc = float(v2_result["test_accuracy"]) * 100
    comparison.append(("Fine-tuned v2", v2_acc))
else:
    comparison.append(("Fine-tuned v2", 88.51))

names = [x[0] for x in comparison]
scores = [x[1] for x in comparison]

plt.figure(figsize=(8, 5))
bars = plt.bar(names, scores)
plt.axhline(90, linestyle="--", label="90% target")
plt.ylim(0, 100)
plt.ylabel("Test accuracy (%)")
plt.title("ConvNeXt-Tiny Model Comparison")
plt.legend()
plt.grid(axis="y", alpha=0.25)

for bar, score in zip(bars, scores):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{score:.2f}%",
        ha="center"
    )

save_plot("05_model_comparison.png")

# Save the model comparison as CSV
with (OUT / "model_comparison.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.writer(f)
    writer.writerow(["Model", "Test accuracy (%)"])
    writer.writerows(comparison)

print("\nALL AVAILABLE PLOTS AND CSV FILES SAVED.")
print("Output folder:", OUT.resolve())
