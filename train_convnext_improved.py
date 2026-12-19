
import csv
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

ROOT = Path("processed_dataset")
BASE = Path("outputs/convnext_tiny")
OUT = Path("outputs/convnext_improved")
PLOTS = OUT / "plots"
OUT.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)

CLASSES = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]
TO_ID = {name: i for i, name in enumerate(CLASSES)}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 16
MAX_EPOCHS = 20
PATIENCE = 5
BASELINE_VAL = 0.8468

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(
        224, scale=(0.80, 1.0), ratio=(0.90, 1.10)
    ),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(
        brightness=0.10, contrast=0.10, saturation=0.08, hue=0.02
    ),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
    transforms.RandomErasing(p=0.10, scale=(0.02, 0.08)),
])

eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])


class AnimalDataset(Dataset):
    def __init__(self, split, tf):
        self.folder = ROOT / split
        self.tf = tf

        with (self.folder / "labels.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            self.rows = list(csv.DictReader(f))

        for row in self.rows:
            row["label"] = row["label"].strip()
            if row["label"] not in TO_ID:
                raise ValueError(f"Unknown label: {row['label']}")
            if not (self.folder / row["filename"]).is_file():
                raise FileNotFoundError(self.folder / row["filename"])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(self.folder / row["filename"]) as im:
            image = self.tf(im.convert("RGB"))
        return image, TO_ID[row["label"]], row["filename"]


train_ds = AnimalDataset("train", train_tf)
valid_ds = AnimalDataset("valid", eval_tf)

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)
valid_loader = DataLoader(
    valid_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

print("Device:", DEVICE)
if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
print("Train images:", len(train_ds))
print("Validation images:", len(valid_ds))

# Start from the strongest existing checkpoint.
model = models.convnext_tiny(weights=None)
model.classifier[2] = nn.Linear(
    model.classifier[2].in_features, len(CLASSES)
)
model.load_state_dict(torch.load(
    BASE / "best_model.pth",
    map_location="cpu",
    weights_only=True
))
model = model.to(DEVICE)

# Measure the baseline using this script's evaluation transform.
use_amp = DEVICE == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)


@torch.inference_mode()
def evaluate(loader, criterion=None, collect=False):
    model.eval()
    ys, preds, records = [], [], []
    loss_total, seen = 0.0, 0

    for images, labels, filenames in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        with torch.autocast(
            "cuda", dtype=torch.float16, enabled=use_amp
        ):
            logits = model(images)
            loss = criterion(logits, labels) if criterion else None

        predictions = logits.argmax(1)
        ys.extend(labels.cpu().tolist())
        preds.extend(predictions.cpu().tolist())

        if loss is not None:
            loss_total += loss.item() * images.size(0)
            seen += images.size(0)

        if collect:
            for filename, true_id, pred_id in zip(
                filenames, labels.cpu().tolist(),
                predictions.cpu().tolist()
            ):
                records.append({
                    "filename": filename,
                    "true": CLASSES[true_id],
                    "predicted": CLASSES[pred_id],
                })

    acc = accuracy_score(ys, preds)
    avg_loss = loss_total / max(seen, 1) if criterion else None
    return acc, avg_loss, ys, preds, records


baseline, _, _, _, _ = evaluate(valid_loader)
print(f"Baseline validation accuracy: {baseline:.2%}")

# Save baseline separately, never overwrite the original checkpoint.
shutil.copy2(BASE / "best_model.pth", OUT / "baseline_model.pth")
shutil.copy2(BASE / "best_model.pth", OUT / "best_model.pth")

# Mild class weighting from training labels only.
counts = np.zeros(len(CLASSES), dtype=np.float32)
for row in train_ds.rows:
    counts[TO_ID[row["label"]]] += 1

weights = 1.0 / np.sqrt(np.maximum(counts, 1))
weights = weights / weights.mean()
criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(weights, device=DEVICE),
    label_smoothing=0.03
)

optimizer = torch.optim.AdamW([
    {"params": model.features.parameters(), "lr": 1.5e-5},
    {"params": model.classifier.parameters(), "lr": 7e-5},
], weight_decay=0.01)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=MAX_EPOCHS, eta_min=1e-6
)

best_val = baseline
best_epoch = 0
stale = 0
history = []

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    loss_sum, seen = 0.0, 0

    for images, labels, _ in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            "cuda", dtype=torch.float16, enabled=use_amp
        ):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        loss_sum += loss.item() * images.size(0)
        seen += images.size(0)

    train_loss = loss_sum / max(seen, 1)
    val_acc, val_loss, _, _, _ = evaluate(
        valid_loader, criterion=criterion
    )
    scheduler.step()

    record = {
        "epoch": epoch,
        "train_loss": float(train_loss),
        "validation_loss": float(val_loss),
        "validation_accuracy": float(val_acc),
        "learning_rate_features": optimizer.param_groups[0]["lr"],
        "learning_rate_classifier": optimizer.param_groups[1]["lr"],
    }
    history.append(record)

    print(
        f"Epoch {epoch}/{MAX_EPOCHS} | "
        f"train loss={train_loss:.4f} | "
        f"val loss={val_loss:.4f} | "
        f"val accuracy={val_acc:.2%} | "
        f"best={best_val:.2%}"
    )

    if val_acc > best_val:
        best_val = val_acc
        best_epoch = epoch
        stale = 0
        torch.save(model.state_dict(), OUT / "best_model.pth")
        print("Saved new best validation checkpoint.")
    else:
        stale += 1
        print(f"No improvement: {stale}/{PATIENCE}")

    with (OUT / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if stale >= PATIENCE:
        print("Early stopping.")
        break

# Save training plots.
epochs = [r["epoch"] for r in history]

plt.figure(figsize=(8, 5))
plt.plot(epochs, [r["train_loss"] for r in history], marker="o")
plt.xlabel("Epoch")
plt.ylabel("Training loss")
plt.title("Improved ConvNeXt-Tiny Training Loss")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS / "training_loss.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(
    epochs,
    [r["validation_accuracy"] * 100 for r in history],
    marker="o", label="Validation accuracy"
)
plt.axhline(90, linestyle="--", label="90% target")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Improved ConvNeXt-Tiny Validation Accuracy")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS / "validation_accuracy.png", dpi=300)
plt.close()

print(f"\nBest validation accuracy: {best_val:.2%} at epoch {best_epoch}")
print("Original test accuracy: 88.89%")

# Do not use test data to select training settings.
# Only evaluate if the new checkpoint beats the original validation baseline.
if best_epoch == 0:
    print("Validation did not improve over baseline.")
    print("Original model remains the best candidate; test evaluation skipped.")
else:
    print("Validation improved. Running final test evaluation once.")

    test_ds = AnimalDataset("test", eval_tf)
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    model.load_state_dict(torch.load(
        OUT / "best_model.pth", map_location=DEVICE, weights_only=True
    ))
    test_acc, _, y_true, y_pred, records = evaluate(
        test_loader, collect=True
    )

    report = classification_report(
        y_true, y_pred, labels=list(range(len(CLASSES))),
        target_names=CLASSES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(
        y_true, y_pred, labels=list(range(len(CLASSES)))
    )

    result = {
        "test_accuracy": float(test_acc),
        "correct": int(sum(a == b for a, b in zip(y_true, y_pred))),
        "test_samples": len(y_true),
        "best_validation_accuracy": float(best_val),
        "best_epoch": best_epoch,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "classes": CLASSES,
    }
    with (OUT / "final_evaluation.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with (OUT / "test_predictions.json").open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    disp = ConfusionMatrixDisplay(cm, display_labels=CLASSES)
    fig, ax = plt.subplots(figsize=(8, 7))
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("Improved ConvNeXt-Tiny Test Confusion Matrix")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS / "test_confusion_matrix.png", dpi=300)
    plt.close()

    print(f"\nFINAL TEST ACCURACY: {test_acc:.2%}")
    print(f"Correct: {result['correct']}/{len(y_true)}")
    print("Results:", OUT.resolve())

print("Plots:", PLOTS.resolve())
print("Original checkpoint was not modified.")
