
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, classification_report

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path("processed_dataset")
CLASSES = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 100

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training device:", device)


class AnimalDataset(Dataset):
    def __init__(self, split, transform):
        self.folder = ROOT / split
        self.data = pd.read_csv(self.folder / "labels.csv")
        self.transform = transform
        self.class_to_idx = {
            name: index for index, name in enumerate(CLASSES)
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image_path = self.folder / row["filename"]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        image = self.transform(image)
        label = self.class_to_idx[row["label"]]
        return image, label


train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_data = AnimalDataset("train", train_transform)
valid_data = AnimalDataset("valid", eval_transform)

train_loader = DataLoader(
    train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)
valid_loader = DataLoader(
    valid_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

# Load pretrained ResNet18 weights
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

# Replace the final layer for our five classes
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model = model.to(device)

# Train the new classification head first
for param in model.parameters():
    param.requires_grad = False

for param in model.fc.parameters():
    param.requires_grad = True

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)

best_accuracy = -1.0
best_state = copy.deepcopy(model.state_dict())

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    # Evaluate on validation data
    model.eval()
    actual, predicted = [], []

    with torch.no_grad():
        for images, labels in valid_loader:
            outputs = model(images.to(device))
            predictions = outputs.argmax(dim=1)

            actual.extend(labels.numpy().tolist())
            predicted.extend(predictions.cpu().numpy().tolist())

    accuracy = accuracy_score(actual, predicted)
    avg_loss = total_loss / len(train_data)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {avg_loss:.4f} | "
        f"Validation accuracy: {accuracy:.4f}"
    )

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_state = copy.deepcopy(model.state_dict())

# Save the best validation checkpoint
model.load_state_dict(best_state)
Path("models").mkdir(exist_ok=True)
torch.save(model.state_dict(), "models/resnet18_animal_behavior_100_epochs.pth")

print("\nBest validation accuracy:", round(best_accuracy, 4))
print("Model saved to models/resnet18_animal_behavior_100_epochs.pth")