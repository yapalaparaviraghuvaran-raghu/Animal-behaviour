
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, classification_report

CLASSES = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]
ROOT = Path("processed_dataset")
DEVICE = torch.device("cpu")


class AnimalDataset(Dataset):
    def __init__(self):
        self.folder = ROOT / "test"
        self.data = pd.read_csv(self.folder / "labels.csv")

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        with Image.open(self.folder / row["filename"]) as image:
            image = self.transform(image.convert("RGB"))

        label = CLASSES.index(row["label"])
        return image, label


model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))

state = torch.load(
    "models/resnet18_finetuned.pth",
    map_location=DEVICE,
    weights_only=True
)
model.load_state_dict(state)
model.to(DEVICE)
model.eval()

loader = DataLoader(
    AnimalDataset(),
    batch_size=16,
    shuffle=False,
    num_workers=0
)

actual, predicted = [], []

with torch.no_grad():
    for images, labels in loader:
        outputs = model(images.to(DEVICE))
        predictions = outputs.argmax(dim=1)

        actual.extend(labels.tolist())
        predicted.extend(predictions.cpu().tolist())

print(
    "\nFine-tuned ResNet18 test accuracy:",
    round(accuracy_score(actual, predicted) * 100, 2),
    "%"
)

print("\nClassification report:")
print(classification_report(
    actual,
    predicted,
    labels=list(range(len(CLASSES))),
    target_names=CLASSES,
    zero_division=0
))