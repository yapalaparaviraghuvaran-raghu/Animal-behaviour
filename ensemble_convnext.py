
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path("processed_dataset")
ORIGINAL = Path("outputs/convnext_tiny/best_model.pth")
FINETUNED = Path("outputs/convnext_tiny_finetune_v2/best_model.pth")
OUT = Path("outputs/convnext_weight_search")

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
        return image, TO_ID[row["label"]]


def load_model(path):
    model = models.convnext_tiny(weights=None)
    model.classifier[2] = nn.Linear(
        model.classifier[2].in_features, len(CLASSES)
    )
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)
    )
    return model.to(DEVICE).eval()


@torch.inference_mode()
def predict(model, loader):
    all_probs, all_labels = [], []
    for images, labels in loader:
        images = images.to(DEVICE)
        if DEVICE == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(images)
        else:
            logits = model(images)
        all_probs.append(torch.softmax(logits.float(), dim=1).cpu())
        all_labels.extend(labels.tolist())
    return torch.cat(all_probs), all_labels


def acc(probs, labels):
    return accuracy_score(labels, probs.argmax(1).tolist())


def main():
    for path in [ORIGINAL, FINETUNED]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {path}")

    OUT.mkdir(parents=True, exist_ok=True)
    print("Device:", DEVICE)
    print("Loading saved models...")
    original = load_model(ORIGINAL)
    fine = load_model(FINETUNED)

    val_loader = DataLoader(
        AnimalDataset("valid"), batch_size=16, shuffle=False
    )
    p_original, y_val = predict(original, val_loader)
    p_fine, _ = predict(fine, val_loader)

    acc_original = acc(p_original, y_val)
    acc_fine = acc(p_fine, y_val)
    print(f"Original validation: {acc_original:.2%}")
    print(f"Fine-tuned validation: {acc_fine:.2%}")

    # Search weights using validation data only.
    candidates = []
    for w in [i / 20 for i in range(21)]:
        probs = w * p_original + (1 - w) * p_fine
        score = acc(probs, y_val)
        candidates.append((score, w))
        print(
            f"Original weight={w:.2f}, fine-tuned weight={1-w:.2f}: "
            f"validation={score:.2%}"
        )

    best_val, best_w = max(candidates, key=lambda item: item[0])
    best_single = max(acc_original, acc_fine)
    print(f"\nBest validation score: {best_val:.2%}")
    print(f"Selected original weight: {best_w:.2f}")
    print(f"Selected fine-tuned weight: {1-best_w:.2f}")

    if best_val <= best_single:
        print(
            "\nNo combination beats the best individual model on validation."
        )
        print("No test-set evaluation performed.")
        print("Keep the original model's 88.89% test result.")
        return

    print("\nValidation improved. Evaluating selected combination once...")
    test_loader = DataLoader(
        AnimalDataset("test"), batch_size=16, shuffle=False
    )
    q_original, y_test = predict(original, test_loader)
    q_fine, _ = predict(fine, test_loader)
    final_probs = best_w * q_original + (1 - best_w) * q_fine
    test_preds = final_probs.argmax(1).tolist()
    test_acc = accuracy_score(y_test, test_preds)
    correct = sum(a == b for a, b in zip(y_test, test_preds))

    result = {
        "original_weight": best_w,
        "finetuned_weight": 1 - best_w,
        "validation_accuracy": float(best_val),
        "test_accuracy": float(test_acc),
        "correct": int(correct),
        "test_samples": len(y_test),
    }
    with (OUT / "result.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"\nFINAL TEST ACCURACY: {test_acc:.2%}")
    print(f"Correct predictions: {correct}/{len(y_test)}")
    print("\nClassification report:")
    print(classification_report(
        y_test, test_preds, labels=list(range(len(CLASSES))),
        target_names=CLASSES, zero_division=0
    ))
    print("Result saved to:", (OUT / "result.json").resolve())


if __name__ == "__main__":
    main()
