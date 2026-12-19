# Animal Behavior Classification — Project Results

## Executive summary

The strongest completed result in this project is a **CNN ensemble**, with
**90.42% accuracy (236/261)** on the held-out test set. It combines a
**ResNet50** checkpoint with a **ConvNeXt-Tiny** checkpoint and uses
horizontal-flip test-time augmentation. The two-model combination was selected
using validation data; the test set was used for the final evaluation.

**This is not a SmolVLM2 result.** SmolVLM2 was evaluated separately: its
zero-shot version scored 71.26%, while the saved fine-tuned adapter scored 0%
because its predictions were empty. The fine-tuned SmolVLM2 adapter should not
be presented as a successful model.

**Recommended result to present as the project's best model:** the
ResNet50 + ConvNeXt-Tiny CNN ensemble at **90.42% held-out test accuracy**.

## Data and evaluation

The prepared dataset contains five behavior classes:
Eating, Walking, Resting, Aggressive, and Attacking.

| Split | Images |
|---|---:|
| Training | 670 |
| Validation | 509 |
| Held-out test | 261 |

Five existing CNN checkpoints were compared. The selected candidate,
`ensemble:resnet50+convnext_90_attempt`, achieved **85.85%** validation
accuracy. Its final test accuracy was **90.42% (236/261)**. The candidate was
chosen on validation performance, not test performance.

## Main result: CNN ensemble

| Metric | Result |
|---|---:|
| Test accuracy | **90.42% (236/261)** |
| Validation accuracy | 85.85% |
| Macro F1 | 90.78% |
| Weighted F1 | 90.51% |

### Per-class test results

| Behavior | Precision | Recall | F1 | Test images |
|---|---:|---:|---:|---:|
| Eating | 98.90% | 90.00% | 94.24% | 100 |
| Walking | 83.08% | 87.10% | 85.04% | 62 |
| Resting | 87.50% | 87.50% | 87.50% | 56 |
| Aggressive | 80.77% | 100.00% | 89.36% | 21 |
| Attacking | 95.65% | 100.00% | 97.78% | 22 |

### Confusion matrix

Rows are actual classes; columns are predicted classes.

| Actual \ Predicted | Eating | Walking | Resting | Aggressive | Attacking |
|---|---:|---:|---:|---:|---:|
| Eating | 90 | 5 | 1 | 3 | 1 |
| Walking | 1 | 54 | 6 | 1 | 0 |
| Resting | 0 | 6 | 49 | 1 | 0 |
| Aggressive | 0 | 0 | 0 | 21 | 0 |
| Attacking | 0 | 0 | 0 | 0 | 22 |

### CNN graphs and detailed results

- [Test confusion matrix](project_run_20261217/test_confusion_matrix.png)
- [Test metrics by class](project_run_20261217/test_class_metrics.png)
- [Validation candidate comparison](project_run_20261217/validation_candidate_accuracy.png)
- [ConvNeXt-Tiny training curves](project_run_20261217/training_curves.png)
- [Full metrics and confusion matrix (JSON)](project_run_20261217/final_evaluation.json)
- [Per-class metrics (CSV)](project_run_20261217/classification_report.csv)
- [Test predictions (JSON)](project_run_20261217/test_predictions.json)

The training curves are the recorded history of the ConvNeXt-Tiny training run;
they are **not** ensemble training curves. The ensemble combines already
trained checkpoints.

## Separate experiment: SmolVLM2

The SmolVLM2 experiment uses
`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`. Its results are separate from the
CNN ensemble results above.

| SmolVLM2 run | Test result | Interpretation |
|---|---:|---|
| Base zero-shot model (no fine-tuning) | **71.26% (186/261)** | Working baseline |
| Fine-tuned LoRA adapter | **0% (0/261)** | Failed run: all 261 predictions were `UNKNOWN` with empty generated outputs |

The adapter's training loss fell close to zero, but its validation accuracy
remained zero in all five recorded epochs. The fine-tuned adapter needs
debugging and should not be reported as a successful classifier.

### SmolVLM2 graphs and detailed results

- [SmolVLM2 test accuracy comparison](smolvlm2_team_lead_package/01_test_accuracy_comparison.png)
- [SmolVLM2 test confusion matrices](smolvlm2_team_lead_package/02_test_confusion_matrices.png)
- [SmolVLM2 fine-tuning history](smolvlm2_team_lead_package/03_finetuning_history.png)
- [SmolVLM2 experiment notes](smolvlm2_team_lead_package/README.md)
- [SmolVLM2 metrics (JSON)](smolvlm2_team_lead_package/results.json)

