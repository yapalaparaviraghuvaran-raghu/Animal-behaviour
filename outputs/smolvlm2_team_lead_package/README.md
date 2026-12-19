# SmolVLM2 Animal Behavior Classification ? Results for Review

## Executive summary

The base SmolVLM2 zero-shot model correctly classified **186 of 261 held-out test images (71.26%)**. The fine-tuned adapter correctly classified **0 of 261 (0.00%)**. The adapter returned `UNKNOWN` with an empty raw output on **261 of 261 test images**. It should **not** be presented as a successful trained model; it is included only for review/reproducibility.

## Test metrics

| Run | Correct | Test accuracy | Macro F1 | Weighted F1 | Unknown/empty outputs |
|---|---:|---:|---:|---:|---:|
| Base zero-shot (no training) | 186/261 | 71.26% | 56.76% | 68.62% | 0/261 |
| Fine-tuned adapter | 0/261 | 0.00% | 0.00% | 0.00% | 261/261 |

- Fine-tuning recorded 5 epochs. The saved best-epoch metadata reports epoch 1, selected on sampled validation accuracy (0.00%).
- Training loss fell from 0.938253 to 2.67628e-05, while sampled validation accuracy stayed at 0% for every recorded epoch. Treat the adapter result as a failed run that needs investigation, not as evidence of successful learning.
- Both models were compared on the same 261-image held-out test split. The base run summary records 2.92 minutes of evaluation; no base-model training was performed.

## Files included

- `01_test_accuracy_comparison.png` ? held-out test accuracy comparison.
- `02_test_confusion_matrices.png` ? test confusion matrices; `UNKNOWN` is shown explicitly for the fine-tuned adapter.
- `03_finetuning_history.png` ? recorded loss and sampled validation accuracy.
- `test_metrics_by_class.csv` and `results.json` ? numeric metrics and confusion-matrix counts.
- `smolvlm2_base_accuracy/` ? original base zero-shot summary and predictions.
- `smolvlm2_behavior/` ? fine-tuned summary, best epoch, history, validation/test predictions, and `best_adapter/` checkpoint files.

## Reproduction / interpretation note

These numbers are copied/derived from the existing result and prediction files in the project. The training history is only five recorded epochs. The fine-tuned model's empty decoded outputs and 0% accuracy warrant debugging before another training run. Do not claim that the fine-tuned adapter achieved the base model's accuracy.
