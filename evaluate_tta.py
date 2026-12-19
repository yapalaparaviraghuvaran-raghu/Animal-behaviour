
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path("processed_dataset")
OUT = Path("outputs/convnext_tiny")
CLASSES = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

class AnimalDataset(Dataset):
    def __init__(self, split):
        self.folder = ROOT / split
        with (self.folder / "labels.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            self.rows = list(csv.DictReader(f))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(self.folder / row["filename"]) as im:
            image = tf(im.convert("RGB"))
        return image, CLASSES.index(row["label"].strip()), row["filename"]

model = models.convnext_tiny(weights=None)
model.classifier[2] = nn.Linear(model.classifier[2].in_features, 5)
state = torch.load(OUT / "best_model.pth", map_location="cpu",
                   weights_only=True)
model.load_state_dict(state)
model.to(DEVICE).eval()

def evaluate(split, use_tta):
    loader = DataLoader(AnimalDataset(split), batch_size=16, shuffle=False)
    true, pred, records = [], [], []

    with torch.inference_mode():
        for images, labels, filenames in loader:
            images = images.to(DEVICE)
            with torch.autocast("cuda", dtype=torch.float16,
                                enabled=DEVICE == "cuda"):
                logits = model(images)
                if use_tta:
                    flipped_logits = model(torch.flip(images, dims=[3]))
                    logits = (logits + flipped_logits) / 2

            predictions = logits.argmax(dim=1).cpu().tolist()
            true.extend(labels.tolist())
            pred.extend(predictions)

            for fn, y, p in zip(filenames, labels.tolist(), predictions):
                records.append({
                    "filename": fn,
                    "true": CLASSES[y],
                    "predicted": CLASSES[p],
                })

    return accuracy_score(true, pred), true, pred, records

print("Device:", DEVICE)
print("Evaluating validation set to select inference method...")
val_standard, _, _, _ = evaluate("valid", False)
val_tta, _, _, _ = evaluate("valid", True)

print(f"Validation accuracy, standard: {val_standard:.2%}")
print(f"Validation accuracy, flip TTA: {val_tta:.2%}")

use_tta = val_tta > val_standard
print("Selected method:", "flip TTA" if use_tta else "standard")

print("Evaluating test set once with selected method...")
test_acc, y_true, y_pred, records = evaluate("test", use_tta)

print(f"FINAL TEST ACCURACY: {test_acc:.2%}")
print("Correct predictions:", sum(a == b for a, b in zip(y_true, y_pred)),
      "/", len(y_true))
print(classification_report(
    y_true, y_pred, labels=list(range(5)),
    target_names=CLASSES, zero_division=0
))
print("Confusion matrix:")
print(confusion_matrix(y_true, y_pred, labels=list(range(5))))

with (OUT / "final_test_predictions.json").open("w", encoding="utf-8") as f:
    json.dump(records, f, indent=2)

with (OUT / "final_evaluation.json").open("w", encoding="utf-8") as f:
    json.dump({
        "validation_standard": val_standard,
        "validation_flip_tta": val_tta,
        "selected_method": "flip_tta" if use_tta else "standard",
        "test_accuracy": test_acc,
        "correct": sum(a == b for a, b in zip(y_true, y_pred)),
        "total": len(y_true),
    }, f, indent=2)

print("Evaluation saved in:", OUT.resolve())
