
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report

ROOT = Path("processed_dataset")
MODEL_PATH = Path("outputs/convnext_tiny/best_model.pth")
OUT = Path("outputs/convnext_tiny/error_analysis")
CLASSES = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]
TO_ID = {name: i for i, name in enumerate(CLASSES)}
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
        for row in self.rows:
            row["label"] = row["label"].strip()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(self.folder / row["filename"]) as im:
            image = tf(im.convert("RGB"))
        return image, TO_ID[row["label"]], row["filename"]


model = models.convnext_tiny(weights=None)
model.classifier[2] = nn.Linear(
    model.classifier[2].in_features, len(CLASSES)
)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
)
model = model.to(DEVICE).eval()

OUT.mkdir(parents=True, exist_ok=True)

for split in ["valid", "test"]:
    # Analyze validation first; don't use test errors to tune the model.
    if split == "test":
        print("\nSkipping test-set error analysis to avoid test-set tuning.")
        continue

    ds = AnimalDataset(split)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    records = []

    with torch.inference_mode():
        for images, labels, filenames in loader:
            images = images.to(DEVICE)
            if DEVICE == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(images)
            else:
                logits = model(images)

            probs = torch.softmax(logits.float(), dim=1).cpu()
            preds = probs.argmax(dim=1).tolist()

            for i, (true_id, pred_id, filename) in enumerate(
                zip(labels.tolist(), preds, filenames)
            ):
                records.append({
                    "filename": filename,
                    "true": CLASSES[true_id],
                    "predicted": CLASSES[pred_id],
                    "confidence": round(float(probs[i, pred_id]), 4),
                    "correct": true_id == pred_id,
                })

    errors = [r for r in records if not r["correct"]]
    output_csv = OUT / f"{split}_misclassified.csv"

    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "filename", "true", "predicted", "confidence", "correct"
        ])
        writer.writeheader()
        writer.writerows(errors)

    y_true = [TO_ID[r["true"]] for r in records]
    y_pred = [TO_ID[r["predicted"]] for r in records]

    print(f"\n{split.upper()} accuracy: "
          f"{sum(r['correct'] for r in records) / len(records):.2%}")
    print("Misclassified images:", len(errors))
    print("\nConfusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))))
    print("\nClassification report:")
    print(classification_report(
        y_true, y_pred, labels=list(range(len(CLASSES))),
        target_names=CLASSES, zero_division=0
    ))
    print("Saved errors to:", output_csv.resolve())

print("\nDone. Original checkpoint was not modified.")
