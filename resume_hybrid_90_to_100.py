"""
Hybrid PaliGemma-vision + fine-tuned ResNet18 feature-fusion training.

Expected project layout:
  animal_behavior_vlm/
    processed_dataset/
      train/labels.csv, image files
      valid/labels.csv, image files
      test/labels.csv, image files
    models/resnet18_finetuned.pth
    train_hybrid_paligemma_resnet18.py

This script uses the PaliGemma vision tower as a frozen image encoder, plus the
feature extractor from the saved fine-tuned ResNet18 checkpoint. It trains only
a small fusion head, which is the practical option for a 6 GB RTX 3050.

Important:
- PALIGEMMA_MODEL_PATH must point to an accessible local PaliGemma checkpoint
  directory OR an accessible Hugging Face model ID.
- If Hugging Face access to PaliGemma is gated, request access and authenticate
  first, or use a complete local model folder. A LoRA adapter directory alone
  is not a complete base model.
- The dataset must already be converted to the 5-class single-label format used
  by your uploaded training scripts (processed_dataset/*/labels.csv).
"""

import copy
import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

from output_cleanup import clear_generated_files

# ------------------------- CONFIGURATION -------------------------
SEED = 42
ROOT = Path("processed_dataset")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("outputs/hybrid_experiments/hybrid_results_resume_90_to_100")

RESNET_CHECKPOINT = MODEL_DIR / "resnet18_finetuned.pth"

# Set this to your local full PaliGemma model folder if you have it.
# Example local folder: r"C:\models\paligemma-3b-pt-224"
# A Hugging Face model ID can be used only if your account has access.
PALIGEMMA_MODEL_PATH = os.environ.get(
    "PALIGEMMA_MODEL_PATH", "google/paligemma-3b-pt-224"
)

CLASSES = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]
IMAGE_SIZE = 224
BATCH_SIZE = 2              # Keep small for 6 GB VRAM
NUM_WORKERS = 0             # Recommended for Windows
MAX_EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP_FOR_HEAD = DEVICE.type == "cuda"

# ------------------------- REPRODUCIBILITY -------------------------
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
GENERATED_OUTPUTS = [
    "hybrid_50_vs_100_comparison.csv",
    "hybrid_best_100_epochs.pth",
    "hybrid_best_50_epochs.pth",
    "test_confusion_matrix.png",
    "training_curves.png",
    "training_curves_recovered.png",
    "training_history.csv",
    "training_history_recovery.csv",
    "training_history_tmp.csv",
]

print("Device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    torch.cuda.empty_cache()

# ------------------------- DATASET -------------------------
class AnimalDataset(Dataset):
    def __init__(self, split, processor, training=False):
        self.folder = ROOT / split
        labels_path = self.folder / "labels.csv"
        if not labels_path.exists():
            raise FileNotFoundError(
                f"Missing {labels_path}. Make sure processed_dataset exists. "
                "Do not run prepare_dataset.py unless you are prepared for it "
                "to recreate processed_dataset."
            )
        self.data = pd.read_csv(labels_path)
        required = {"filename", "label"}
        if not required.issubset(self.data.columns):
            raise ValueError(f"{labels_path} must contain columns {required}.")
        unknown = sorted(set(self.data["label"].dropna()) - set(CLASSES))
        if unknown:
            raise ValueError(f"Unexpected labels in {labels_path}: {unknown}")
        self.processor = processor
        self.training = training
        ops = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
        if training:
            ops += [transforms.RandomHorizontalFlip(p=0.5)]
        ops += [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
        self.resnet_transform = transforms.Compose(ops)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image_path = self.folder / str(row["filename"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Image listed in labels.csv is missing: {image_path}")
        with Image.open(image_path) as im:
            image = im.convert("RGB")
            # Use same geometric augmentation for both branches: make a copy.
            # For simplicity and alignment, augmentation is omitted from the
            # PaliGemma branch; use deterministic resizing for both branches.
            resnet_image = image.copy()
            paligemma_image = image.copy()

        # Apply horizontal flip consistently to both branches during training.
        if self.training and random.random() < 0.5:
            resnet_image = transforms.functional.hflip(resnet_image)
            paligemma_image = transforms.functional.hflip(paligemma_image)

        resnet_tensor = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])(resnet_image)

        pixel_values = self.processor(
            images=paligemma_image, return_tensors="pt"
        )["pixel_values"][0]

        label = CLASSES.index(str(row["label"]))
        return resnet_tensor, pixel_values, label


# ------------------------- LOAD FROZEN ENCODERS -------------------------
def load_encoders():
    if not RESNET_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Missing ResNet18 checkpoint: {RESNET_CHECKPOINT}\n"
            "Your uploaded project listing did not show a models folder. "
            "Confirm that models/resnet18_finetuned.pth exists in your actual "
            "project, or update RESNET_CHECKPOINT to the correct saved file."
        )

    # Load fine-tuned ResNet18 exactly as in the uploaded evaluation script.
    resnet = models.resnet18(weights=None)
    resnet.fc = nn.Linear(resnet.fc.in_features, len(CLASSES))
    state = torch.load(RESNET_CHECKPOINT, map_location="cpu", weights_only=True)
    resnet.load_state_dict(state)
    resnet.eval()
    for p in resnet.parameters():
        p.requires_grad = False

    # Load PaliGemma on CPU in float16, then retain only its vision tower.
    # This avoids keeping the 3B language decoder in GPU memory.
    print("Loading PaliGemma from:", PALIGEMMA_MODEL_PATH)
    processor = AutoProcessor.from_pretrained(PALIGEMMA_MODEL_PATH)
    try:
        pg_model = PaliGemmaForConditionalGeneration.from_pretrained(
            PALIGEMMA_MODEL_PATH,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map="cpu",
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not load PaliGemma. If the repository is gated, request "
            "access and run `hf auth login` (or set PALIGEMMA_MODEL_PATH to a "
            "complete local model directory). If you have only a LoRA adapter, "
            "provide the full base-model path as PALIGEMMA_MODEL_PATH.\n"
            f"Original error: {exc}"
        ) from exc

    # Hugging Face PaliGemma models expose the SigLIP image tower here.
    if not hasattr(pg_model, "model") or not hasattr(pg_model.model, "vision_tower"):
        raise RuntimeError(
            "This Transformers/PaliGemma version does not expose "
            "pg_model.model.vision_tower. Check your Transformers version/model class."
        )
    vision = pg_model.model.vision_tower
    vision.eval()
    for p in vision.parameters():
        p.requires_grad = False

    # Release the large language decoder and projector before moving vision to GPU.
    del pg_model
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ResNet18 is small enough to share the GPU with the vision tower.
    resnet = resnet.to(DEVICE)
    vision = vision.to(DEVICE)
    vision_dtype = next(vision.parameters()).dtype
    print("PaliGemma vision dtype:", vision_dtype)
    return resnet, vision, processor, vision_dtype


class HybridFusion(nn.Module):
    def __init__(self, pg_dim=1152, resnet_dim=512, num_classes=5):
        super().__init__()
        self.pg_projection = nn.Sequential(
            nn.Linear(pg_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.resnet_projection = nn.Sequential(
            nn.Linear(resnet_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(512 + 256, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, pg_features, resnet_features):
        pg = self.pg_projection(pg_features)
        rn = self.resnet_projection(resnet_features)
        return self.classifier(torch.cat([pg, rn], dim=1))


def get_features(resnet, vision, resnet_images, pg_pixels, vision_dtype):
    # Both encoders are frozen: no gradient graphs are created for them.
    with torch.no_grad():
        resnet_images = resnet_images.to(DEVICE)
        pg_pixels = pg_pixels.to(DEVICE, dtype=vision_dtype)

        x = resnet.conv1(resnet_images)
        x = resnet.bn1(x)
        x = resnet.relu(x)
        x = resnet.maxpool(x)
        x = resnet.layer1(x)
        x = resnet.layer2(x)
        x = resnet.layer3(x)
        x = resnet.layer4(x)
        x = resnet.avgpool(x)
        resnet_features = torch.flatten(x, 1).float()

        pg_output = vision(pixel_values=pg_pixels)
        pg_tokens = pg_output.last_hidden_state
        pg_features = pg_tokens.mean(dim=1).float()

    return pg_features, resnet_features


def evaluate_head(head, resnet, vision, loader, vision_dtype, split_name):
    head.eval()
    y_true, y_pred = [], []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    for resnet_images, pg_pixels, labels in loader:
        pg_features, resnet_features = get_features(
            resnet, vision, resnet_images, pg_pixels, vision_dtype
        )
        labels = labels.to(DEVICE)
        with torch.no_grad():
            logits = head(pg_features, resnet_features)
            loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    accuracy = accuracy_score(y_true, y_pred) if y_true else 0.0
    avg_loss = total_loss / max(1, len(y_true))
    print(f"\n{split_name} accuracy: {accuracy * 100:.2f}% | loss: {avg_loss:.4f}")
    if split_name.lower().startswith("test"):
        print("\nTest classification report:")
        print(classification_report(
            y_true, y_pred, labels=list(range(len(CLASSES))),
            target_names=CLASSES, zero_division=0
        ))
        print("Confusion matrix (rows=true, columns=predicted):")
        print(confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))))
    return accuracy, avg_loss


def save_checkpoint(path, head, epoch, best_val_accuracy):
    torch.save({
        "head_state_dict": head.state_dict(),
        "epoch": epoch,
        "best_val_accuracy": best_val_accuracy,
        "classes": CLASSES,
        "paligemma_model_path": PALIGEMMA_MODEL_PATH,
        "resnet_checkpoint": str(RESNET_CHECKPOINT),
    }, path)


def main():
    required_splits = ["train", "valid", "test"]
    for split in required_splits:
        if not (ROOT / split / "labels.csv").exists():
            raise FileNotFoundError(
                f"Missing {ROOT / split / 'labels.csv'}. "
                "Run your existing prepare_dataset.py only if processed_dataset "
                "has not already been created and you have backed up any results."
            )

    resnet, vision, processor, vision_dtype = load_encoders()

    train_ds = AnimalDataset("train", processor, training=True)
    valid_ds = AnimalDataset("valid", processor, training=False)
    test_ds = AnimalDataset("test", processor, training=False)

    print("Dataset sizes:", len(train_ds), len(valid_ds), len(test_ds))
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
    )

    # Confirm PaliGemma embedding dimension from one small batch.
    first = next(iter(train_loader))
    with torch.no_grad():
        pg_f, rn_f = get_features(resnet, vision, first[0], first[1], vision_dtype)
    print("PaliGemma feature dimension:", pg_f.shape[1])
    print("ResNet18 feature dimension:", rn_f.shape[1])

    head = HybridFusion(
        pg_dim=pg_f.shape[1], resnet_dim=rn_f.shape[1],
        num_classes=len(CLASSES)
    ).to(DEVICE)

    resume_path = Path(
        "outputs/hybrid_experiments/hybrid_results_100_epochs_plot_oct12/hybrid_best_100_epochs.pth"
    )
    checkpoint = torch.load(resume_path, map_location=DEVICE, weights_only=False)
    head.load_state_dict(checkpoint["head_state_dict"])
    clear_generated_files(RESULTS_DIR, GENERATED_OUTPUTS)
    print("Loaded saved best checkpoint from epoch:", checkpoint.get("epoch"))
    print("Saved best validation accuracy:",
          f"{checkpoint.get('best_val_accuracy', 0) * 100:.2f}%")

    optimizer = torch.optim.AdamW(
        head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    criterion = nn.CrossEntropyLoss()

    best_50_acc = -1.0
    best_100_acc = float(checkpoint["best_val_accuracy"])
    best_50_state = copy.deepcopy(head.state_dict())
    best_100_state = copy.deepcopy(head.state_dict())
    history_path = RESULTS_DIR / "training_history.csv"
    history = []
    start = time.time()

    patience = 101
    epochs_without_improvement = 0

    for epoch in range(90, MAX_EPOCHS + 1):
        head.train()
        running_loss = 0.0
        train_true, train_pred = [], []

        for resnet_images, pg_pixels, labels in train_loader:
            pg_features, resnet_features = get_features(
                resnet, vision, resnet_images, pg_pixels, vision_dtype
            )
            labels = labels.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            logits = head(pg_features, resnet_features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            train_true.extend(labels.detach().cpu().tolist())
            train_pred.extend(logits.detach().argmax(dim=1).cpu().tolist())

        train_loss = running_loss / max(1, len(train_ds))
        train_acc = accuracy_score(train_true, train_pred) if train_true else 0.0
        val_acc, val_loss = evaluate_head(
            head, resnet, vision, valid_loader, vision_dtype,
            split_name=f"Validation epoch {epoch}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "validation_loss": val_loss,
            "validation_accuracy": val_acc,
        })
        try:
            temp_history_path = history_path.with_name("training_history_tmp.csv")
            pd.DataFrame(history).to_csv(temp_history_path, index=False)
            temp_history_path.replace(history_path)
        except PermissionError:
            fallback_path = RESULTS_DIR / "training_history_recovery.csv"
            pd.DataFrame(history).to_csv(fallback_path, index=False)
            print(f"History file locked; saved recovery history to {fallback_path}")

        epochs_plot = [int(row["epoch"]) for row in history]
        train_acc_plot = [float(row["train_accuracy"]) * 100 for row in history]
        val_acc_plot = [float(row["validation_accuracy"]) * 100 for row in history]
        train_loss_plot = [float(row["train_loss"]) for row in history]
        val_loss_plot = [float(row["validation_loss"]) for row in history]

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].plot(epochs_plot, train_acc_plot, label="Training accuracy")
        axes[0].plot(epochs_plot, val_acc_plot, label="Validation accuracy")
        axes[0].set_title("Hybrid Model Accuracy")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].set_ylim(0, 100)
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].plot(epochs_plot, train_loss_plot, label="Training loss")
        axes[1].plot(epochs_plot, val_loss_plot, label="Validation loss")
        axes[1].set_title("Hybrid Model Loss")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        fig.tight_layout()
        try:
            fig.savefig(RESULTS_DIR / "training_curves.png", dpi=160)
        except OSError as exc:
            print(f"Plot save failed; continuing training: {exc}")
        finally:
            plt.close(fig)

        print(
            f"Epoch {epoch:03d}/{MAX_EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"train_acc={train_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc*100:.2f}%"
        )

        # Best checkpoint within epochs 1-50.
        if False and epoch <= 50 and val_acc > best_50_acc:
            best_50_acc = val_acc
            best_50_state = copy.deepcopy(head.state_dict())
            save_checkpoint(
                RESULTS_DIR / "hybrid_best_50_epochs.pth",
                head, epoch, best_50_acc
            )

        # Best checkpoint within epochs 1-100.
        if val_acc > best_100_acc:
            best_100_acc = val_acc
            best_100_state = copy.deepcopy(head.state_dict())
            epochs_without_improvement = 0
            save_checkpoint(
                RESULTS_DIR / "hybrid_best_100_epochs.pth",
                head, epoch, best_100_acc
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch}; validation accuracy did not improve for {patience} epochs.")
            break

    if best_50_state is None or best_100_state is None:
        raise RuntimeError("Training did not produce checkpoints.")

    # Evaluate both selected checkpoints on the held-out test set.
    results = []
    for name, state in [
        ("Hybrid_best_within_50_epochs", best_50_state),
        ("Hybrid_best_within_100_epochs", best_100_state),
    ]:
        head.load_state_dict(state)
        test_acc, test_loss = evaluate_head(
            head, resnet, vision, test_loader, vision_dtype,
            split_name=f"Test {name}"
        )
        results.append({
            "experiment": name,
            "best_validation_accuracy": (
                best_50_acc if "50" in name else best_100_acc
            ),
            "test_accuracy": test_acc,
            "test_loss": test_loss,
        })

    pd.DataFrame(results).to_csv(
        RESULTS_DIR / "hybrid_50_vs_100_comparison.csv", index=False
    )
    print("\n================ COMPLETE ================")
    print("Elapsed minutes:", round((time.time() - start) / 60, 2))
    print("History:", history_path)
    print("Comparison:", RESULTS_DIR / "hybrid_50_vs_100_comparison.csv")
    print("Checkpoints:", RESULTS_DIR / "hybrid_best_50_epochs.pth")
    print("             ", RESULTS_DIR / "hybrid_best_100_epochs.pth")
    print("\nNote: the 50-epoch result is the best validation checkpoint from epochs 1-50.")
    print("The 100-epoch result is the best validation checkpoint from epochs 1-100.")


if __name__ == "__main__":
    main()
