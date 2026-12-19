# Animal Behavior Classification

A machine learning project for classifying animal behavior from images into five categories:

- Eating
- Walking
- Resting
- Aggressive
- Attacking

The project includes experiments with ResNet, ConvNeXt, hybrid architectures, ensembles, and vision-language models such as SmolVLM2 and LLaVA. Dataset preparation, training, evaluation, and comparison scripts are provided in the project root.

## Dataset

The original Roboflow dataset is stored in `dataset/` and is organized into `train/`, `valid/`, and `test/` splits. It is licensed under **CC BY 4.0** and was created by a Roboflow user.

Source ZIP archives are retained in `dataset/archives/`.

Preparation and processing are handled by `prepare_dataset.py`:

1. Reads `_classes.csv` from each dataset split.
2. Keeps only images with exactly one target class.
3. Balances the training split across the five classes.
4. Writes copied images and `labels.csv` files to `processed_dataset/`.

`processed_dataset/` is the normalized dataset used by most training and evaluation scripts.

## Project Structure

```text
AnimalBehaviorProject/
├── dataset/                 # Original Roboflow data
│   └── archives/            # Preserved source ZIP archives
├── processed_dataset/       # Prepared train, valid, and test splits
├── models/                  # Saved model weights
├── outputs/                 # Results, plots, predictions, and checkpoints
│   ├── hybrid_experiments/  # Hybrid experiment runs and comparison results
│   ├── evaluation_100_epochs/
│   └── reports/             # Dataset and model comparison reports
├── archive/
│   └── legacy_scripts/      # Preserved historical script snapshots
├── evaluate_*.py            # Model evaluation scripts
├── train_*.py               # Training experiments
├── ensemble_convnext.py     # ConvNeXt ensemble experiment
├── prepare_dataset.py       # Dataset preparation
└── README.md
```

## Requirements

A Python 3.10 or newer environment is recommended. The project commonly uses:

- PyTorch
- torchvision
- Pillow
- NumPy
- pandas
- scikit-learn
- matplotlib
- seaborn
- transformers
- peft
- accelerate
- bitsandbytes

A CUDA-enabled PyTorch installation is recommended for training. Scripts automatically fall back to CPU where supported.

## Windows Setup

Run commands from the project root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision torchaudio pillow numpy pandas scikit-learn matplotlib seaborn transformers peft accelerate bitsandbytes
```

If PowerShell blocks virtual environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

For CUDA support, install a PyTorch build that matches your NVIDIA driver and CUDA toolkit. CPU-only PyTorch can also run many scripts, but training will be substantially slower.

## Prepare the Dataset

```powershell
python prepare_dataset.py
```

This recreates `processed_dataset/train`, `processed_dataset/valid`, and `processed_dataset/test`. The script also generates `labels.csv` for each split.

## Training

### ResNet18

```powershell
python train_resnet18_v2.py
```

### ConvNeXt

```powershell
python train_convnext.py
```

The ConvNeXt script saves the best validation checkpoint and training/test outputs under `outputs/convnext_tiny/`.

Additional ConvNeXt experiments include:

```powershell
python train_convnext_improved.py
python train_convnext_90_attempt.py
python finetune_convnext_v2.py
```

### Hybrid and ensemble models

```powershell
python train_hybrid_paligemma_resnet18.py
python ensemble_convnext.py
```

### Vision-language models

For the SmolVLM2 LoRA workflow:

```powershell
python train_smolvlm2_behavior.py --diagnose-existing
python train_smolvlm2_behavior.py
```

The first command checks an existing adapter without training. The second starts a corrected fine-tuning run. Results are written to `outputs/smolvlm2_behavior_corrected/`.

Other scripts include SmolVLM2 and LLaVA variants:

```powershell
python train_smolvlm2_behavior_2.py
python train_smolvlm2_repaired.py
python train_llava.py
python train_llava_50epochs.py
```

## Evaluation

Evaluate a saved ResNet18 model:

```powershell
python evaluate_model.py
```

Other common evaluation entry points include:

```powershell
python evaluate_resnet18_v2.py
python evaluate_ensemble_90.py
python evaluate_smolvlm2_accuracy.py
python evaluate_tta.py
```

Evaluation output generally includes test accuracy, a classification report, a confusion matrix, and prediction or metrics files depending on the script.

## Results and Outputs

- `models/` contains standalone saved model weights.
- `outputs/` contains model-specific checkpoints, histories, plots, and predictions.
- `outputs/hybrid_experiments/` contains hybrid model runs and comparisons.
- `outputs/evaluation_100_epochs/` contains 100-epoch evaluation records.
- `outputs/reports/` contains dataset and model comparison reports.
- `archive/legacy_scripts/` preserves historical training-script snapshots.

Generated model weights, plots, and training histories are not recreated by `prepare_dataset.py`; they are written by the corresponding training or evaluation script.

## Dataset Attribution

The source dataset is available on Roboflow Universe: <https://universe.roboflow.com/zoo-ctwym/animal-behavior-y82su>

Dataset metadata and license text are also included in:

- `dataset/README.dataset.txt`
- `dataset/README.roboflow.txt`
