
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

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
            image = image.convert("RGB")
            image = self.transform(image)

        label = CLASSES.index(row["label"])
        return image, label


model = models.mobilenet_v2(weights=None)
input_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(input_features, len(CLASSES))

state = torch.load(
    "models/mobilenetv2_animal_behavior.pth",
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

actual = []
predicted = []

with torch.no_grad():
    for images, labels in loader:
        outputs = model(images.to(DEVICE))
        predictions = outputs.argmax(dim=1)

        actual.extend(labels.tolist())
        predicted.extend(predictions.cpu().tolist())

print(
    "\nTEST ACCURACY:",
    round(accuracy_score(actual, predicted) * 100, 2),
    "%"
)

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    actual,
    predicted,
    labels=list(range(len(CLASSES))),
    target_names=CLASSES,
    zero_division=0
))

print("CONFUSION MATRIX (rows = actual, columns = predicted):")
print(confusion_matrix(
    actual,
    predicted,
    labels=list(range(len(CLASSES)))
))