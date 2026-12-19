
import csv
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

ROOT = Path("processed_dataset")
BASE = Path("outputs/convnext_tiny")
OUT = Path("outputs/convnext_tiny_finetune_v2")
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]
TO_ID = {name: i for i, name in enumerate(CLASSES)}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16
MAX_EPOCHS = 10
PATIENCE = 3

train_tf = transforms.Compose([
    transforms.Resize((240, 240)),
    transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(
        brightness=0.08, contrast=0.08, saturation=0.05
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),
])

eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),
])


class AnimalDataset(Dataset):
    def __init__(self, split, tf):
        self.folder = ROOT / split
        with (self.folder / "labels.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            self.rows = list(csv.DictReader(f))

        self.tf = tf
        for row in self.rows:
            row["label"] = row["label"].strip()
            if row["label"] not in TO_ID:
                raise ValueError("Unknown label: " + row["label"])
            if not (self.folder / row["filename"]).is_file():
                raise FileNotFoundError(self.folder / row["filename"])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.folder / row["filename"]) as im:
            image = self.tf(im.convert("RGB"))
        return image, TO_ID[row["label"]], row["filename"]


train_ds = AnimalDataset("train", train_tf)
valid_ds = AnimalDataset("valid", eval_tf)
test_ds = AnimalDataset("test", eval_tf)

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)
valid_loader = DataLoader(
    valid_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)
test_loader = DataLoader(
    test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

use_amp = DEVICE == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

print("Device:", DEVICE)
if use_amp:
    print("GPU:", torch.cuda.get_device_name(0))
print("Dataset sizes:", len(train_ds), len(valid_ds), len(test_ds))

model = models.convnext_tiny(weights=None)
model.classifier[2] = nn.Linear(
    model.classifier[2].in_features, len(CLASSES)
)
model.load_state_dict(
    torch.load(BASE / "best_model.pth", map_location="cpu",
               weights_only=True)
)
model = model.to(DEVICE)


def evaluate(loader, collect=False, criterion=None):
    model.eval()
    y_true, y_pred, records = [], [], []
    loss_sum = 0.0
    seen = 0

    with torch.inference_mode():
        for images, labels, filenames in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=use_amp
            ):
                logits = model(images)
                loss = criterion(logits, labels) if criterion else None

            preds = logits.argmax(dim=1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

            if loss is not None:
                loss_sum += loss.item() * images.size(0)
                seen += images.size(0)

            if collect:
                for fn, yt, yp in zip(
                    filenames, labels.cpu().tolist(), preds.cpu().tolist()
                ):
                    records.append({
                        "filename": fn,
                        "true": CLASSES[yt],
                        "predicted": CLASSES[yp],
                    })

    avg_loss = loss_sum / max(seen, 1) if criterion else None
    return accuracy_score(y_true, y_pred), y_true, y_pred, records, avg_loss


# Baseline validation evaluation: protects the existing best model.
baseline_acc, _, _, _, _ = evaluate(valid_loader)
print(f"Baseline validation accuracy: {baseline_acc:.2%}")

best_acc = baseline_acc
stale = 0
history = []

best_path = OUT / "best_model.pth"
shutil.copy2(BASE / "best_model.pth", best_path)

# Less movement in pretrained features; more learning in the classifier.
optimizer = torch.optim.AdamW([
    {"params": model.features.parameters(), "lr": 1e-5},
    {"params": model.classifier.parameters(), "lr": 5e-5},
], weight_decay=0.01)

# Mild class weighting, based only on the training labels.
counts = np.zeros(len(CLASSES), dtype=np.float32)
for row in train_ds.rows:
    counts[TO_ID[row["label"]]] += 1

weights = 1.0 / np.sqrt(np.maximum(counts, 1))
weights = weights / weights.mean()
criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE),
    label_smoothing=0.02,
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=1
)

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    loss_sum = 0.0
    seen = 0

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
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        loss_sum += loss.item() * images.size(0)
        seen += images.size(0)

    train_loss = loss_sum / max(seen, 1)
    val_acc, _, _, _, val_loss = evaluate(
        valid_loader, criterion=criterion
    )
    scheduler.step(val_acc)

    record = {
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_loss": val_loss,
        "validation_accuracy": val_acc,
        "best_validation_accuracy": max(best_acc, val_acc),
    }
    history.append(record)

    print(
        f"Epoch {epoch}/{MAX_EPOCHS} | "
        f"train loss={train_loss:.4f} | "
        f"val loss={val_loss:.4f} | "
        f"val accuracy={val_acc:.2%} | "
        f"best={best_acc:.2%}"
    )

    if val_acc > best_acc:
        best_acc = val_acc
        stale = 0
        torch.save(model.state_dict(), best_path)
        print("Saved improved validation checkpoint.")
    else:
        stale += 1
        print(f"No validation improvement: {stale}/{PATIENCE}")

    with (OUT / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if stale >= PATIENCE:
        print("Early stopping.")
        break

# Test set is used only for this final evaluation.
model.load_state_dict(torch.load(
    best_path, map_location=DEVICE, weights_only=True
))
test_acc, y_true, y_pred, records, _ = evaluate(
    test_loader, collect=True
)

report = classification_report(
    y_true, y_pred, labels=list(range(len(CLASSES))),
    target_names=CLASSES, output_dict=True, zero_division=0
)
cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))

result = {
    "model": "ConvNeXt-Tiny fine-tuning v2",
    "test_accuracy": float(test_acc),
    "correct": int(sum(a == b for a, b in zip(y_true, y_pred))),
    "test_samples": len(y_true),
    "baseline_test_accuracy": 0.8889,
    "best_validation_accuracy": float(best_acc),
    "classification_report": report,
    "confusion_matrix": cm.tolist(),
    "classes": CLASSES,
}

with (OUT / "final_evaluation.json").open("w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)

with (OUT / "test_predictions.json").open("w", encoding="utf-8") as f:
    json.dump(records, f, indent=2)

print("\nFINAL TEST ACCURACY:", f"{test_acc:.2%}")
print("Correct:", result["correct"], "/", len(y_true))
print("Original test accuracy: 88.89%")
print("Results saved in:", OUT.resolve())
print("Original checkpoint remains unchanged.")
