
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

CLASSES = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]

ROOT = Path("processed_dataset")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
EPOCHS = 100


class AnimalDataset(Dataset):
    def __init__(self, split, training=False):
        self.folder = ROOT / split
        self.data = pd.read_csv(self.folder / "labels.csv")

        if training:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225]
                )
            ])
        else:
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


train_loader = DataLoader(
    AnimalDataset("train", training=True),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

valid_loader = DataLoader(
    AnimalDataset("valid"),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Load pretrained MobileNetV2
model = models.mobilenet_v2(
    weights=models.MobileNet_V2_Weights.DEFAULT
)

# Freeze pretrained feature layers
for param in model.features.parameters():
    param.requires_grad = False

# Replace the final classification layer
input_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(input_features, len(CLASSES))

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.classifier.parameters(),
    lr=0.001
)

best_accuracy = 0.0

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # Evaluate on validation data
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in valid_loader:
            outputs = model(images.to(DEVICE))
            predictions = outputs.argmax(dim=1)

            correct += (predictions.cpu() == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {total_loss / len(train_loader):.4f} | "
        f"Validation accuracy: {accuracy:.4f}"
    )

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        torch.save(
            model.state_dict(),
            MODEL_DIR / "mobilenetv2_animal_behavior_100_epochs.pth"
        )

print(f"\nBest validation accuracy: {best_accuracy:.4f}")
print("Model saved to models/mobilenetv2_animal_behavior_100_epochs.pth")