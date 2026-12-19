
import json
from pathlib import Path

import matplotlib.pyplot as plt

BASE = Path("outputs/llava_onevision_50epochs")
OUT = BASE / "plots"
OUT.mkdir(parents=True, exist_ok=True)

history_file = BASE / "history.jsonl"

if not history_file.exists():
    raise FileNotFoundError(f"History not found: {history_file}")

history = []
with history_file.open(encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            history.append(json.loads(line))

if not history:
    raise ValueError("Training history is empty.")

print("History records:", len(history))
print("Fields:", list(history[0].keys()))
print("Last record:", history[-1])

def get_value(record, *keys):
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]
    return None

epochs = [
    int(get_value(r, "epoch") or i + 1)
    for i, r in enumerate(history)
]

losses = [
    get_value(r, "train_loss", "training_loss", "loss")
    for r in history
]
val_acc = [
    get_value(
        r, "pilot_validation_accuracy",
        "validation_accuracy", "val_accuracy"
    )
    for r in history
]

# Plot training loss
valid_loss = [
    (e, float(v)) for e, v in zip(epochs, losses) if v is not None
]
if valid_loss:
    plt.figure(figsize=(8, 5))
    plt.plot(
        [x[0] for x in valid_loss],
        [x[1] for x in valid_loss],
        marker="o"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.title("LLaVA-OneVision Training Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = OUT / "training_loss.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print("Saved:", path.resolve())

# Plot pilot validation accuracy
valid_acc = [
    (e, float(v)) for e, v in zip(epochs, val_acc) if v is not None
]
if valid_acc:
    values = [
        v * 100 if v <= 1 else v for _, v in valid_acc
    ]
    plt.figure(figsize=(8, 5))
    plt.plot(
        [e for e, _ in valid_acc],
        values,
        marker="o",
        label="Pilot validation accuracy"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("LLaVA-OneVision Pilot Validation Accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = OUT / "validation_accuracy.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print("Saved:", path.resolve())

# Save a readable JSON summary
summary = {
    "epochs_recorded": len(history),
    "best_pilot_validation_accuracy": (
        max(v for _, v in valid_acc) if valid_acc else None
    ),
    "history_file": str(history_file),
}
with (OUT / "summary.json").open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\nResults folder:", OUT.resolve())
print("Plot generation finished.")
