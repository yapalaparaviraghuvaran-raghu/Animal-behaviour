
"""
SmolVLM2-500M LoRA fine-tuning for AnimalBehaviorProject.

Run from the project root.

First diagnose the existing adapter without training:
    python train_smolvlm2_behavior.py --diagnose-existing

Train a corrected run:
    python train_smolvlm2_behavior.py

Reads processed_dataset/{train,valid,test}/labels.csv.
New results: outputs/smolvlm2_behavior_corrected
Training and measured evaluation plots are saved with the results.
"""

import csv
import json
import random
import re
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import AutoProcessor, AutoModelForImageTextToText


# -------------------- CONFIGURATION --------------------

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

ROOT = Path("processed_dataset")
OUT = Path("outputs/smolvlm2_behavior_corrected")
OUT.mkdir(parents=True, exist_ok=True)

EPOCHS = 200
LR = 5e-5
MAX_NEW_TOKENS = 12
VAL_SUBSET_PER_EPOCH = 100
IMAGE_SIZE = 512
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_ORDER = [
    "Eating",
    "Walking",
    "Resting",
    "Aggressive",
    "Attacking",
]

PROMPT = (
    "Classify the animal's visible behavior in this image. "
    "Choose exactly one label from this list: "
    "Eating, Walking, Resting, Aggressive, Attacking. "
    "Return only the label, with no explanation."
)

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# -------------------- DATASET --------------------

def read_split(split):
    folder = ROOT / split
    csv_path = folder / "labels.csv"

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Missing {csv_path}. Run from the project root."
        )

    with csv_path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    items = []

    for row in rows:
        filename = row["filename"].strip()
        label = row["label"].strip()
        image_path = folder / filename

        if image_path.is_file() and label in CLASS_ORDER:
            items.append((image_path, label))

    if not items:
        raise RuntimeError(
            f"No supported images found in {folder}"
        )

    return items


def move_inputs(batch):
    return {
        key: value.to(DEVICE) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def make_user_messages():
    return [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": PROMPT},
        ],
    }]


# -------------------- MODEL AND PROCESSOR --------------------

def load_processor():
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    # Reduce image-processing memory where supported.
    try:
        processor.image_processor.size = {
            "longest_edge": IMAGE_SIZE
        }
    except Exception:
        pass

    try:
        processor.image_processor.max_image_size = {
            "longest_edge": IMAGE_SIZE
        }
    except Exception:
        pass

    return processor


def load_base(use_cache=False):
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=(
            torch.float16
            if DEVICE.type == "cuda"
            else torch.float32
        ),
        low_cpu_mem_usage=True,
    )

    model.config.use_cache = use_cache
    return model


# -------------------- CORRECTED TRAINING LABELS --------------------

def encode_training_example(processor, image, label):
    user_messages = make_user_messages()

    prompt_text = processor.apply_chat_template(
        user_messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    # Explicit text content for the assistant's target label.
    full_messages = user_messages + [{
        "role": "assistant",
        "content": [
            {"type": "text", "text": label}
        ],
    }]

    full_text = processor.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    prompt_batch = processor(
        text=prompt_text,
        images=[image],
        return_tensors="pt",
    )

    full_batch = processor(
        text=full_text,
        images=[image],
        return_tensors="pt",
    )

    labels = full_batch["input_ids"].clone()

    # Find the actual common token prefix instead of blindly assuming
    # the separately processed prompt length is always correct.
    prompt_ids = prompt_batch["input_ids"][0].tolist()
    full_ids = full_batch["input_ids"][0].tolist()

    common_prefix = 0

    for prompt_id, full_id in zip(prompt_ids, full_ids):
        if prompt_id != full_id:
            break
        common_prefix += 1

    labels[:, :common_prefix] = -100

    if "attention_mask" in full_batch:
        labels[full_batch["attention_mask"] == 0] = -100

    target_ids = labels[0][labels[0] != -100].tolist()

    if not target_ids:
        raise RuntimeError(
            "No assistant target tokens remain after masking. "
            "Check the processor chat template."
        )

    # Verify that the model is actually being trained on the class name.
    if not getattr(encode_training_example, "_debug_printed", False):
        target_text = processor.tokenizer.decode(
            target_ids,
            skip_special_tokens=False,
        )

        print(
            "Training target check:",
            repr(target_text),
            flush=True,
        )

        encode_training_example._debug_printed = True

    full_batch["labels"] = labels

    return move_inputs(full_batch)


# -------------------- CORRECTED PREDICTION DECODING --------------------

def predict_one(model, processor, image, debug=False):
    prompt_text = processor.apply_chat_template(
        make_user_messages(),
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=prompt_text,
        images=[image],
        return_tensors="pt",
    )

    inputs = move_inputs(inputs)
    input_ids = inputs["input_ids"]
    prompt_length = input_ids.shape[1]

    model.eval()

    with torch.inference_mode():
        if DEVICE.type == "cuda":
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):
                generated = model.generate(
                    **inputs,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=MAX_NEW_TOKENS,
                    use_cache=True,
                )
        else:
            generated = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=MAX_NEW_TOKENS,
                use_cache=True,
            )

    # IMPORTANT:
    # Only slice off the prompt if the generated sequence actually
    # starts with the same input token IDs.
    contains_prompt = (
        generated.ndim == 2
        and generated.shape[1] >= prompt_length
        and torch.equal(
            generated[:, :prompt_length],
            input_ids,
        )
    )

    if contains_prompt:
        new_tokens = generated[:, prompt_length:]
    else:
        # Some model/API combinations may return only continuation tokens.
        new_tokens = generated

    answer = processor.batch_decode(
        new_tokens,
        skip_special_tokens=True,
    )[0].strip()

    # Don't silently accept empty output. Capture token diagnostics.
    if not answer:
        full_decoded = processor.batch_decode(
            generated,
            skip_special_tokens=True,
        )[0].strip()

        if debug:
            print("DEBUG input shape:", tuple(input_ids.shape))
            print("DEBUG generated shape:", tuple(generated.shape))
            print("DEBUG prompt prefix matched:", contains_prompt)
            print("DEBUG generated IDs:", generated[0].tolist())
            print("DEBUG full decoded sequence:", repr(full_decoded))

        # Do not classify from the full prompt: it contains all five
        # class names and could produce a false prediction.
        answer = ""

    cleaned = re.sub(r"[^A-Za-z ]+", " ", answer).strip()

    for class_name in CLASS_ORDER:
        if re.search(
            r"\b" + re.escape(class_name) + r"\b",
            cleaned,
            flags=re.IGNORECASE,
        ):
            return class_name, answer

    if debug:
        print("DEBUG decoded answer:", repr(answer))

    return "UNKNOWN", answer


# -------------------- EVALUATION --------------------

def evaluate(
    model,
    processor,
    items,
    title,
    max_items=None,
    debug_first=False,
):
    model.eval()

    chosen = items if max_items is None else items[:max_items]

    correct = 0
    predictions = []

    for i, (image_path, truth) in enumerate(chosen, 1):
        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB").resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )

        prediction, raw_output = predict_one(
            model,
            processor,
            image,
            debug=(debug_first and i == 1),
        )

        correct += int(prediction == truth)

        predictions.append({
            "filename": image_path.name,
            "true": truth,
            "predicted": prediction,
            "raw_output": raw_output,
        })

        if i % 25 == 0 or i == len(chosen):
            unknown_count = sum(
                row["predicted"] == "UNKNOWN"
                for row in predictions
            )

            print(
                f"{title}: {i}/{len(chosen)}; "
                f"accuracy={correct / i * 100:.2f}%; "
                f"unknown={unknown_count}",
                flush=True,
            )

    accuracy = correct / max(1, len(chosen))
    return accuracy, predictions


def save_training_plot(history_path, output_path):
    with history_path.open(encoding="utf-8") as file:
        history = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if not history:
        raise RuntimeError(f"No training history found in {history_path}")

    epochs = [record["epoch"] for record in history]
    losses = [record["train_loss"] for record in history]
    validation_accuracies = [
        record["validation_sample_accuracy"] * 100
        for record in history
    ]
    recorded_epochs = max(epochs)
    displayed_epochs = max(EPOCHS, recorded_epochs)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, losses, marker=".", linewidth=1.5)
    axes[0].set_title(
        f"Training loss ({displayed_epochs} configured; "
        f"{recorded_epochs} recorded)"
    )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_xlim(1, displayed_epochs)
    axes[0].text(
        0.98,
        0.95,
        "Unrecorded epochs are not shown",
        transform=axes[0].transAxes,
        ha="right",
        va="top",
        fontsize=8,
    )
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, validation_accuracies, marker=".", linewidth=1.5)
    axes[1].axhline(
        90,
        color="red",
        linestyle="--",
        linewidth=1,
        label="90% reference",
    )
    axes[1].set_title(
        f"Validation accuracy ({displayed_epochs} configured; "
        f"{recorded_epochs} recorded)"
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)
    axes[1].set_xlim(1, displayed_epochs)
    axes[1].text(
        0.98,
        0.85,
        "Unrecorded epochs are not shown",
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=8,
    )
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_evaluation_plot(validation_accuracy, test_accuracy, output_path):
    names = ["Full validation", "Test"]
    accuracies = [validation_accuracy * 100, test_accuracy * 100]

    fig, axis = plt.subplots(figsize=(10, 5.5))
    bars = axis.bar(names, accuracies, color="#2878b5")
    axis.axhline(
        90,
        color="#1683c4",
        linestyle="--",
        linewidth=2,
        label="90% target",
    )
    axis.bar_label(bars, fmt="%.2f%%", padding=4)
    axis.set_ylim(0, 100)
    axis.set_ylabel("Accuracy (%)")
    axis.set_title("SmolVLM2 Model Accuracy")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_confusion_matrix_plot(
    validation_predictions,
    test_predictions,
    output_path,
):
    predicted_labels = CLASS_ORDER + ["UNKNOWN"]
    prediction_sets = [
        ("Full validation", validation_predictions),
        ("Test", test_predictions),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for axis, (title, predictions) in zip(axes, prediction_sets):
        matrix = [
            [0 for _ in predicted_labels]
            for _ in CLASS_ORDER
        ]

        for row in predictions:
            if row["true"] not in CLASS_ORDER:
                raise ValueError(
                    f"Unexpected true label in {title} predictions: "
                    f"{row['true']!r}"
                )
            predicted = row["predicted"]
            if predicted not in predicted_labels:
                raise ValueError(
                    f"Unexpected predicted label in {title} predictions: "
                    f"{predicted!r}"
                )
            matrix[CLASS_ORDER.index(row["true"])][
                predicted_labels.index(predicted)
            ] += 1

        image = axis.imshow(matrix, cmap="Blues")
        axis.set_title(f"{title} confusion matrix")
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_xticks(
            range(len(predicted_labels)),
            predicted_labels,
            rotation=35,
            ha="right",
        )
        axis.set_yticks(range(len(CLASS_ORDER)), CLASS_ORDER)

        for actual_index, counts in enumerate(matrix):
            for predicted_index, count in enumerate(counts):
                axis.text(
                    predicted_index,
                    actual_index,
                    str(count),
                    ha="center",
                    va="center",
                )

        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


# -------------------- DIAGNOSE EXISTING ADAPTER --------------------

def diagnose_existing(processor, test_items):
    # Read the existing adapter without overwriting or retraining it.
    adapter_dir = Path("outputs/smolvlm2_behavior/best_adapter")

    if not adapter_dir.is_dir():
        raise FileNotFoundError(
            f"Existing adapter not found: {adapter_dir}\n"
            "Check that the previous training run saved best_adapter."
        )

    print("Loading existing adapter:", adapter_dir.resolve())
    print("No training will be performed.")

    base = load_base(use_cache=True)
    model = PeftModel.from_pretrained(
        base,
        adapter_dir,
    ).to(DEVICE)

    model.eval()

    sample = test_items[:10]

    accuracy, predictions = evaluate(
        model,
        processor,
        sample,
        "Diagnostic",
        debug_first=True,
    )

    print("\nDiagnostic predictions:")

    for row in predictions:
        print(
            f"True={row['true']:<12} "
            f"Predicted={row['predicted']:<12} "
            f"Raw={row['raw_output']!r}"
        )

    diagnostic_path = OUT / "generation_diagnostic.json"

    diagnostic_path.write_text(
        json.dumps(predictions, indent=2),
        encoding="utf-8",
    )

    print(f"\nDiagnostic accuracy: {accuracy * 100:.2f}%")
    print("Diagnostic saved to:", diagnostic_path.resolve())


# -------------------- TRAINING --------------------

def train(processor, train_items, valid_items, test_items):
    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("Model:", MODEL_ID)
    print(
        f"Dataset sizes: train={len(train_items)}, "
        f"valid={len(valid_items)}, test={len(test_items)}"
    )
    print(f"Training epochs: {EPOCHS}")
    print("New outputs:", OUT.resolve())

    model = load_base(use_cache=False)

    try:
        model.gradient_checkpointing_enable()

        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    except Exception as exc:
        print("Gradient checkpointing note:", exc)

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config).to(DEVICE)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ],
        lr=LR,
        weight_decay=0.01,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=DEVICE.type == "cuda",
    )

    validation_sample = valid_items.copy()
    random.Random(SEED).shuffle(validation_sample)

    validation_sample = validation_sample[
        :min(VAL_SUBSET_PER_EPOCH, len(validation_sample))
    ]

    history_path = OUT / "history.jsonl"
    history_path.write_text("", encoding="utf-8")

    best_accuracy = -1.0
    best_epoch = 0
    best_adapter = OUT / "best_adapter"

    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()

        indices = list(range(len(train_items)))
        random.shuffle(indices)

        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        epoch_start = time.time()

        for step, index in enumerate(indices, 1):
            image_path, label = train_items[index]

            with Image.open(image_path) as image_file:
                image = image_file.convert("RGB").resize(
                    (IMAGE_SIZE, IMAGE_SIZE)
                )

            batch = encode_training_example(
                processor,
                image,
                label,
            )

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=DEVICE.type == "cuda",
            ):
                outputs = model(**batch)
                loss = outputs.loss / 4.0

            scaler.scale(loss).backward()

            if step % 4 == 0 or step == len(indices):
                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    [
                        parameter
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    ],
                    1.0,
                )

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            total_loss += float(loss.detach().item()) * 4.0

            if step % 50 == 0 or step == len(indices):
                print(
                    f"Epoch {epoch}/{EPOCHS}: "
                    f"{step}/{len(indices)} images; "
                    f"average loss={total_loss / step:.4f}",
                    flush=True,
                )

            del batch, outputs, loss

        average_loss = total_loss / max(1, len(train_items))

        validation_accuracy, _ = evaluate(
            model,
            processor,
            validation_sample,
            f"Epoch {epoch} validation",
            debug_first=(epoch == 1),
        )

        record = {
            "epoch": epoch,
            "train_loss": average_loss,
            "validation_sample_accuracy": validation_accuracy,
            "seconds": time.time() - epoch_start,
        }

        with history_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

        print(
            f"Epoch {epoch}: loss={average_loss:.4f}; "
            f"validation={validation_accuracy * 100:.2f}%; "
            f"time={(time.time() - epoch_start) / 60:.1f} min",
            flush=True,
        )

        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            best_epoch = epoch

            model.save_pretrained(best_adapter)
            processor.save_pretrained(best_adapter)

            (OUT / "best_epoch.json").write_text(
                json.dumps(record, indent=2),
                encoding="utf-8",
            )

            print("Saved best adapter:", best_adapter, flush=True)

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    del model

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    # Reload the best adapter for final evaluation.
    base = load_base(use_cache=True)

    model = PeftModel.from_pretrained(
        base,
        best_adapter,
    ).to(DEVICE)

    model.eval()

    full_validation_accuracy, validation_predictions = evaluate(
        model,
        processor,
        valid_items,
        "FULL validation",
    )

    (OUT / "validation_predictions.json").write_text(
        json.dumps(validation_predictions, indent=2),
        encoding="utf-8",
    )

    test_accuracy, test_predictions = evaluate(
        model,
        processor,
        test_items,
        "FINAL test",
    )

    (OUT / "test_predictions.json").write_text(
        json.dumps(test_predictions, indent=2),
        encoding="utf-8",
    )

    summary = {
        "model": MODEL_ID,
        "best_epoch": best_epoch,
        "best_validation_sample_accuracy": best_accuracy,
        "full_validation_accuracy": full_validation_accuracy,
        "test_accuracy": test_accuracy,
        "test_correct": sum(
            row["predicted"] == row["true"]
            for row in test_predictions
        ),
        "test_total": len(test_predictions),
        "classes": CLASS_ORDER,
        "adapter": str(best_adapter),
    }

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    save_training_plot(
        history_path,
        OUT / "training_curves.png",
    )
    save_evaluation_plot(
        full_validation_accuracy,
        test_accuracy,
        OUT / "evaluation_accuracy.png",
    )
    save_confusion_matrix_plot(
        validation_predictions,
        test_predictions,
        OUT / "confusion_matrices.png",
    )

    print("\n=== SMOLVLM2 RESULTS ===")
    print("Best epoch:", best_epoch)
    print(f"Best validation sample: {best_accuracy * 100:.2f}%")
    print(
        f"Full validation: {full_validation_accuracy * 100:.2f}%"
    )
    print(
        f"Test accuracy: {test_accuracy * 100:.2f}% "
        f"({summary['test_correct']}/{summary['test_total']})"
    )
    print("Results saved to:", OUT.resolve())
    print(
        "Plots saved to:",
        OUT / "training_curves.png",
        "and",
        OUT / "evaluation_accuracy.png",
    )
    print(f"Elapsed time: {(time.time() - start_time) / 60:.1f} minutes")


# -------------------- MAIN --------------------

def main():
    processor = load_processor()

    if "--diagnose-existing" in sys.argv:
        test_items = read_split("test")
        diagnose_existing(processor, test_items)
        return

    train_items = read_split("train")
    valid_items = read_split("valid")
    test_items = read_split("test")

    train(
        processor,
        train_items,
        valid_items,
        test_items,
    )


if __name__ == "__main__":
    main()
