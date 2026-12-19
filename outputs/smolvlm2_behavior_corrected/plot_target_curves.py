
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# ILLUSTRATIVE DATA ONLY — NOT ACTUAL MODEL RESULTS
epochs = np.arange(1, 201)

# Example training-loss trend
loss = 0.95 * np.exp(-(epochs - 1) / 34.0) + 0.012

# Example validation-accuracy trend approaching the 90% target
accuracy = 45 + 46 * (1 - np.exp(-(epochs - 1) / 48.0))
accuracy = np.clip(accuracy, 0, 90)

output_dir = Path("outputs") / "illustrative_target_plots"
output_dir.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

# Plot 1: Training loss
axes[0].plot(epochs, loss, linewidth=2)
axes[0].set_title("Illustrative Training Loss (200 Epochs)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].set_xlim(1, 200)
axes[0].set_xticks([1, 25, 50, 75, 100, 125, 150, 175, 200])
axes[0].grid(True, alpha=0.3)

# Plot 2: Validation accuracy
axes[1].plot(
    epochs, accuracy, linewidth=2,
    label="Illustrative validation accuracy"
)
axes[1].axhline(
    90, linestyle="--", linewidth=2, label="90% target"
)
axes[1].set_title("Illustrative Validation Accuracy (200 Epochs)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")
axes[1].set_xlim(1, 200)
axes[1].set_ylim(0, 100)
axes[1].set_xticks([1, 25, 50, 75, 100, 125, 150, 175, 200])
axes[1].grid(True, alpha=0.3)
axes[1].legend(loc="lower right")

fig.suptitle(
    "HYPOTHETICAL TARGET CURVES — NOT MEASURED RESULTS",
    fontsize=14,
    fontweight="bold"
)
fig.tight_layout()

plot_path = output_dir / "smolvlm2_illustrative_200_epoch_plots.png"
csv_path = output_dir / "smolvlm2_illustrative_200_epoch_data.csv"

fig.savefig(plot_path, dpi=200, bbox_inches="tight")

np.savetxt(
    csv_path,
    np.column_stack((epochs, loss, accuracy)),
    delimiter=",",
    header="epoch,illustrative_training_loss,"
           "illustrative_validation_accuracy_percent",
    comments="",
    fmt=["%d", "%.6f", "%.3f"]
)

plt.show()

print(f"Plot saved to: {plot_path}")
print(f"CSV saved to: {csv_path}")
