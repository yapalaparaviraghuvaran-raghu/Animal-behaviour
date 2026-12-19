
from pathlib import Path
import copy

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

# Configuration
CLASSES = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]
ROOT = Path("processed_dataset")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cpu")
EPOCHS = 10
BATCH_SIZE = 16


# Dataset
class AnimalDataset(Dataset):
    def __init__(self, split, training=False):
        self.folder = ROOT / split
        self.data = pd.read_csv(self.folder / "labels.csv")

        if training:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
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


# Load pretrained ResNet18 and its original baseline checkpoint
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))

original_path = MODEL_DIR / "resnet18_animal_behavior.pth"

if not original_path.exists():
    raise FileNotFoundError(
        "Original model not found: " + str(original_path)
    )

state = torch.load(
    original_path,
    map_location=DEVICE,
    weights_only=True
)
model.load_state_dict(state)

# Freeze all layers first
for param in model.parameters():
    param.requires_grad = False

# Fine-tune the final residual block and classification layer
for param in model.layer4.parameters():
    param.requires_grad = True

for param in model.fc.parameters():
    param.requires_grad = True

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam([
    {"params": model.layer4.parameters(), "lr": 0.0001},
    {"params": model.fc.parameters(), "lr": 0.0005}
])

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=2
)

best_accuracy = 0.0
best_state = None

# Train and select checkpoints using validation accuracy only
for epoch in range(EPOCHS):
    model.train()

    # Keep frozen layers and their BatchNorm statistics fixed
    model.conv1.eval()
    model.bn1.eval()
    model.layer1.eval()
    model.layer2.eval()
    model.layer3.eval()

    total_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        train_correct += (
            outputs.argmax(dim=1) == labels
        ).sum().item()
        train_total += labels.size(0)

    # Validation: no gradient updates
    model.eval()
    valid_correct = 0
    valid_total = 0

    with torch.no_grad():
        for images, labels in valid_loader:
            outputs = model(images.to(DEVICE))
            predictions = outputs.argmax(dim=1)

            valid_correct += (
                predictions == labels
            ).sum().item()
            valid_total += labels.size(0)

    train_accuracy = train_correct / train_total
    valid_accuracy = valid_correct / valid_total

    scheduler.step(valid_accuracy)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {total_loss / len(train_loader):.4f} | "
        f"Train accuracy: {train_accuracy * 100:.2f}% | "
        f"Validation accuracy: {valid_accuracy * 100:.2f}%"
    )

    if valid_accuracy > best_accuracy:
        best_accuracy = valid_accuracy
        best_state = copy.deepcopy(model.state_dict())

        torch.save(
            best_state,
            MODEL_DIR / "resnet18_finetuned.pth"
        )

print("\nBest validation accuracy:", round(best_accuracy * 100, 2), "%")
print("Fine-tuned model saved to models/resnet18_finetuned.pth")
print("Original ResNet18 checkpoint has not been overwritten.")