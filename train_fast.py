
import csv
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path("processed_dataset")
OUT = Path("outputs/resnet50_fast")
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]
TO_ID = {name: i for i, name in enumerate(CLASSES)}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16
MAX_EPOCHS = 20
PATIENCE = 5

train_tf = transforms.Compose([
    transforms.Resize((240, 240)),
    transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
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
            image = im.convert("RGB")
            image = self.tf(image)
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

print("Device:", DEVICE)
if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
print("Dataset sizes:", len(train_ds), len(valid_ds), len(test_ds))
print("Loading pretrained ResNet50...")

weights = ResNet50_Weights.DEFAULT
model = models.resnet50(weights=weights)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=2
)
use_amp = DEVICE == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

def evaluate(loader, collect=False):
    model.eval()
    y_true, y_pred, records = [], [], []
    with torch.inference_mode():
        for images, labels, filenames in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(images)
            preds = logits.argmax(dim=1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            if collect:
                for fn, yt, yp in zip(filenames, labels.cpu().tolist(),
                                      preds.cpu().tolist()):
                    records.append({
                        "filename": fn,
                        "true": CLASSES[yt],
                        "predicted": CLASSES[yp],
                    })
    return accuracy_score(y_true, y_pred), y_true, y_pred, records

best_acc = -1.0
stale = 0
history = []

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    loss_sum, seen = 0.0, 0

    for images, labels, _ in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        loss_sum += loss.item() * images.size(0)
        seen += images.size(0)

    val_acc, _, _, _ = evaluate(valid_loader)
    scheduler.step(val_acc)
    train_loss = loss_sum / max(seen, 1)
    record = {
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_accuracy": val_acc,
    }
    history.append(record)
    print(
        f"Epoch {epoch}/{MAX_EPOCHS} | "
        f"loss={train_loss:.4f} | validation accuracy={val_acc:.2%}"
    )

    if val_acc > best_acc:
        best_acc = val_acc
        stale = 0
        torch.save(model.state_dict(), OUT / "best_model.pth")
        with (OUT / "best_validation.json").open("w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        print("Saved best checkpoint.")
    else:
        stale += 1

    with (OUT / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if stale >= PATIENCE:
        print("Early stopping: validation accuracy has stopped improving.")
        break

print("\nLoading best validation checkpoint for final test evaluation...")
model.load_state_dict(torch.load(
    OUT / "best_model.pth", map_location=DEVICE, weights_only=True
))
test_acc, y_true, y_pred, records = evaluate(test_loader, collect=True)

print(f"\nFINAL TEST ACCURACY: {test_acc:.2%}")
print("\nClassification report:")
print(classification_report(
    y_true, y_pred, labels=list(range(len(CLASSES))),
    target_names=CLASSES, zero_division=0
))
print("Confusion matrix (rows=true, columns=predicted):")
print(confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))))

with (OUT / "test_predictions.json").open("w", encoding="utf-8") as f:
    json.dump(records, f, indent=2)

print("Results saved in:", OUT.resolve())
