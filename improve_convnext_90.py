
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import csv
from sklearn.metrics import accuracy_score

ROOT = Path("processed_dataset")
CHECKPOINT = Path("outputs/convnext_tiny/best_model.pth")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]
TO_ID = {name: i for i, name in enumerate(CLASSES)}

norm = transforms.Normalize(
    [0.485, 0.456, 0.406],
    [0.229, 0.224, 0.225]
)
tf_base = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(), norm
])
tf_crop = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(), norm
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
            image = im.convert("RGB").copy()
        return image, TO_ID[row["label"]]

def collate(batch):
    return [item[0] for item in batch], torch.tensor(
        [item[1] for item in batch]
    )

model = models.convnext_tiny(weights=None)
model.classifier[2] = nn.Linear(
    model.classifier[2].in_features, len(CLASSES)
)
model.load_state_dict(torch.load(
    CHECKPOINT, map_location="cpu", weights_only=True
))
model = model.to(DEVICE).eval()

@torch.inference_mode()
def evaluate(split):
    loader = DataLoader(
        AnimalDataset(split), batch_size=16, shuffle=False,
        num_workers=0, collate_fn=collate
    )
    probs = {k: [] for k in ["original", "center_crop", "flip_average"]}
    actual = []

    for images, labels in loader:
        actual.extend(labels.tolist())
        base = torch.stack([tf_base(im) for im in images]).to(DEVICE)
        crop = torch.stack([tf_crop(im) for im in images]).to(DEVICE)
        flipped = torch.flip(base, dims=[3])

        predictions = {}
        for name, batch in [
            ("original", base),
            ("center_crop", crop),
            ("flipped", flipped)
        ]:
            if DEVICE == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(batch)
            else:
                logits = model(batch)
            predictions[name] = torch.softmax(
                logits.float(), dim=1
            ).cpu()

        probs["original"].append(predictions["original"])
        probs["center_crop"].append(predictions["center_crop"])
        probs["flip_average"].append(
            (predictions["original"] + predictions["flipped"]) / 2
        )

    probs = {k: torch.cat(v) for k, v in probs.items()}
    scores = {
        k: accuracy_score(actual, v.argmax(1).tolist())
        for k, v in probs.items()
    }
    return scores, probs, actual

print("Device:", DEVICE)
print("Checking validation set first...")
val_scores, _, _ = evaluate("valid")

for name, score in val_scores.items():
    print(f"{name}: {score:.2%}")

best_name = max(val_scores, key=val_scores.get)

if val_scores[best_name] <= val_scores["original"]:
    print("\nNo augmentation improved validation accuracy.")
    print("Original checkpoint remains unchanged.")
else:
    print(f"\nBest validation strategy: {best_name}")
    print("Evaluating the selected strategy on the test set once...")
    test_scores, _, _ = evaluate("test")
    print("Test results:")
    for name, score in test_scores.items():
        print(f"{name}: {score:.2%}")
    print("Selected test accuracy:", f"{test_scores[best_name]:.2%}")
