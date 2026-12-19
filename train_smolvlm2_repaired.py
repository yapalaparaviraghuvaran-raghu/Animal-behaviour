
"""
SmolVLM2 LoRA training for AnimalBehaviorProject.

Run from:
C:\\Users\\yapal\\OneDrive\\Desktop\\AnimalBehaviorProject

Input:
processed_dataset/train/labels.csv
processed_dataset/valid/labels.csv
processed_dataset/test/labels.csv

New output:
outputs/smolvlm2_behavior_repaired_v2

Earlier experiment outputs are not overwritten.
"""

import csv
import gc
import json
import random
import re
import time
from pathlib import Path

import torch
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoProcessor, AutoModelForImageTextToText


# ---------------- CONFIGURATION ----------------

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
DATA_ROOT = Path("processed_dataset")
OUTPUT_DIR = Path("outputs/smolvlm2_behavior_repaired_v2")

CLASSES = [
    "Eating",
    "Walking",
    "Resting",
    "Aggressive",
    "Attacking",
]

PROMPT = (
    "Classify the animal's visible behavior in this image. "
    "Choose exactly one label from this list: Eating, Walking, "
    "Resting, Aggressive, Attacking. "
    "Return only the label, with no explanation."
)

EPOCHS = 5
LEARNING_RATE = 5e-5
GRAD_ACCUM_STEPS = 4
MAX_NEW_TOKENS = 12
VAL_SAMPLES_PER_EPOCH = 100
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
torch.manual_seed(SEED)

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is unavailable. Activate your project .venv and "
        "verify that torch.cuda.is_available() is True."
    )

torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0), flush=True)
print("Model:", MODEL_ID, flush=True)
print("Output:", OUTPUT_DIR.resolve(), flush=True)


# ---------------- DATASET ----------------

def read_split(split_name):
    folder = DATA_ROOT / split_name
    csv_path = folder / "labels.csv"

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Missing {csv_path}. Run from the project root."
        )

    with csv_path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    items = []

    for row in rows:
        if "filename" not in row or "label" not in row:
            raise ValueError(
                f"{csv_path} must contain filename and label columns."
            )

        filename = row["filename"].strip()
        label = row["label"].strip()
        image_path = folder / filename

        if label not in CLASSES:
            raise ValueError(
                f"Unsupported label {label!r} in {csv_path}"
            )

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        items.append((image_path, label))

    if not items:
        raise RuntimeError(f"No images found in {folder}")

    return items


train_items = read_split("train")
valid_items = read_split("valid")
test_items = read_split("test")

print(
    f"Dataset: train={len(train_items)}, "
    f"valid={len(valid_items)}, test={len(test_items)}",
    flush=True,
)


# ---------------- MODEL ----------------

print("Loading pretrained processor...", flush=True)
processor = AutoProcessor.from_pretrained(MODEL_ID)

# Do not override the image processor's pretrained settings.
# This avoids introducing inconsistent image-token expansion.

print("Loading pretrained model...", flush=True)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
)

model.config.use_cache = False

try:
    model.gradient_checkpointing_enable()

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

except Exception as exc:
    print("Gradient-checkpointing warning:", repr(exc), flush=True)


lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.to(DEVICE)
model.print_trainable_parameters()

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE,
    weight_decay=0.01,
)

scaler = torch.amp.GradScaler("cuda", enabled=True)


# ---------------- INPUT HELPERS ----------------

def load_image(image_path):
    # Let the pretrained processor handle image resizing and tiling.
    with Image.open(image_path) as image:
        return image.convert("RGB")


def move_inputs(batch):
    result = {}

    for key, value in batch.items():
        if torch.is_tensor(value):
            result[key] = value.to(DEVICE)
        else:
            result[key] = value

    return result


def make_user_messages():
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]


# ---------------- TRAINING ENCODER ----------------

def encode_training_example(image, target_label, verbose=False):
    """
    Build a multimodal training example and supervise only the exact
    class-label tokens. Prompt tokens are masked with -100.
    """

    messages = make_user_messages()
    messages.append(
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": target_label}
            ],
        }
    )

    full_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    batch = processor(
        text=full_text,
        images=[image],
        return_tensors="pt",
    )

    input_ids = batch["input_ids"]

    # Initially mask every token.
    labels = torch.full_like(input_ids, -100)

    if "attention_mask" in batch:
        valid_length = int(
            batch["attention_mask"][0].sum().item()
        )
    else:
        valid_length = input_ids.shape[1]

    tokenizer = processor.tokenizer
    candidates = []

    # Tokenization can differ depending on the preceding whitespace.
    for variant in (
        target_label,
        " " + target_label,
        "\n" + target_label,
    ):
        token_ids = tokenizer.encode(
            variant,
            add_special_tokens=False,
        )

        if token_ids and token_ids not in candidates:
            candidates.append(token_ids)

    # The prompt itself contains the class names. Search near the end
    # of the sequence to locate the assistant's actual answer.
    search_start = max(0, valid_length - 24)
    matches = []

    for token_ids in candidates:
        width = len(token_ids)

        for start in range(
            search_start,
            valid_length - width + 1,
        ):
            end = start + width
            actual = input_ids[0, start:end].tolist()

            if actual == token_ids:
                matches.append((start, end, token_ids))

    if not matches:
        tail = tokenizer.decode(
            input_ids[0, search_start:valid_length].cpu(),
            skip_special_tokens=False,
        )

        raise RuntimeError(
            f"Could not locate target {target_label!r}. "
            f"Processed sequence tail: {tail!r}. "
            "Training aborted before updating the model."
        )

    start, end, matched_tokens = max(
        matches,
        key=lambda match: match[0],
    )

    # Only the class-label tokens contribute to the loss.
    labels[0, start:end] = input_ids[0, start:end]

    if "attention_mask" in batch:
        labels[batch["attention_mask"] == 0] = -100

    decoded_target = tokenizer.decode(
        labels[0, start:end].cpu(),
        skip_special_tokens=False,
    )

    if target_label.lower() not in decoded_target.lower():
        raise RuntimeError(
            f"Target verification failed: expected "
            f"{target_label!r}, decoded {decoded_target!r}"
        )

    if verbose:
        print(
            f"Target check PASSED: {target_label}; "
            f"token span={start}:{end}; "
            f"token count={len(matched_tokens)}; "
            f"decoded={decoded_target!r}",
            flush=True,
        )

    batch["labels"] = labels
    return move_inputs(batch)


# ---------------- PREDICTION ----------------

def predict_one(image):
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
    prompt_length = inputs["input_ids"].shape[1]

    model.eval()

    with torch.inference_mode():
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):
            generated = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=MAX_NEW_TOKENS,
            )

    answer = processor.batch_decode(
        generated[:, prompt_length:],
        skip_special_tokens=True,
    )[0].strip()

    for class_name in CLASSES:
        pattern = r"\b" + re.escape(class_name) + r"\b"

        if re.search(pattern, answer, flags=re.IGNORECASE):
            return class_name, answer

    return "UNKNOWN", answer


# ---------------- EVALUATION ----------------

def evaluate(items, title, max_items=None):
    model.eval()

    selected = (
        items if max_items is None else items[:max_items]
    )

    correct = 0
    predictions = []

    for index, (image_path, truth) in enumerate(
        selected, start=1
    ):
        image = load_image(image_path)
        predicted, raw_output = predict_one(image)

        correct += int(predicted == truth)

        predictions.append(
            {
                "filename": image_path.name,
                "true": truth,
                "predicted": predicted,
                "raw_output": raw_output,
            }
        )

        if index % 25 == 0 or index == len(selected):
            accuracy = 100.0 * correct / index

            print(
                f"{title}: {index}/{len(selected)}; "
                f"accuracy={accuracy:.2f}%",
                flush=True,
            )

        del image

    accuracy = correct / max(1, len(selected))
    return accuracy, predictions


# ---------------- PREFLIGHT ----------------

print("\nRunning training preflight...", flush=True)

first_path, first_label = train_items[0]
first_image = load_image(first_path)

preflight = encode_training_example(
    first_image,
    first_label,
    verbose=True,
)

supervised_tokens = int(
    (preflight["labels"] != -100).sum().item()
)

if supervised_tokens == 0:
    raise RuntimeError(
        "Preflight failed: no supervised answer tokens. "
        "Training has been aborted."
    )

print(
    f"Preflight PASSED: {supervised_tokens} supervised token(s).",
    flush=True,
)

del first_image, preflight
torch.cuda.empty_cache()


# Save settings and start a fresh history in the new output folder.
config = {
    "model": MODEL_ID,
    "classes": CLASSES,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "gradient_accumulation_steps": GRAD_ACCUM_STEPS,
    "seed": SEED,
    "train_count": len(train_items),
    "validation_count": len(valid_items),
    "test_count": len(test_items),
    "image_processor_settings": "pretrained defaults unchanged",
    "loss_targets": "class-label tokens only",
}

(OUTPUT_DIR / "run_config.json").write_text(
    json.dumps(config, indent=2),
    encoding="utf-8",
)

history_path = OUTPUT_DIR / "history.jsonl"
history_path.write_text("", encoding="utf-8")

validation_sample = valid_items.copy()
random.Random(SEED).shuffle(validation_sample)
validation_sample = validation_sample[
    :min(VAL_SAMPLES_PER_EPOCH, len(validation_sample))
]

best_validation_accuracy = -1.0
best_epoch = 0
best_adapter_dir = OUTPUT_DIR / "best_adapter"
start_time = time.time()


# ---------------- TRAINING LOOP ----------------

for epoch in range(1, EPOCHS + 1):
    model.train()

    indices = list(range(len(train_items)))
    random.shuffle(indices)

    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    epoch_start = time.time()

    for step, item_index in enumerate(indices, start=1):
        image_path, truth = train_items[item_index]
        image = load_image(image_path)

        batch = encode_training_example(image, truth)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):
            output = model(**batch)
            raw_loss = output.loss
            loss = raw_loss / GRAD_ACCUM_STEPS

        scaler.scale(loss).backward()

        if (
            step % GRAD_ACCUM_STEPS == 0
            or step == len(indices)
        ):
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                [
                    p for p in model.parameters()
                    if p.requires_grad
                ],
                max_norm=1.0,
            )

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += float(raw_loss.detach().float().item())

        if step % 50 == 0 or step == len(indices):
            print(
                f"Epoch {epoch}/{EPOCHS}: "
                f"{step}/{len(indices)} images; "
                f"mean loss={total_loss / step:.4f}",
                flush=True,
            )

        del image, batch, output, raw_loss, loss

    average_loss = total_loss / max(1, len(train_items))

    val_accuracy, val_predictions = evaluate(
        validation_sample,
        f"Epoch {epoch} validation sample",
    )

    epoch_minutes = (time.time() - epoch_start) / 60.0

    record = {
        "epoch": epoch,
        "train_loss": average_loss,
        "validation_sample_accuracy": val_accuracy,
        "epoch_minutes": epoch_minutes,
    }

    with history_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")

    print(
        f"Epoch {epoch} complete: "
        f"loss={average_loss:.4f}; "
        f"validation accuracy={val_accuracy * 100:.2f}%; "
        f"time={epoch_minutes:.1f} min",
        flush=True,
    )

    if val_accuracy > best_validation_accuracy:
        best_validation_accuracy = val_accuracy
        best_epoch = epoch

        model.save_pretrained(best_adapter_dir)
        processor.save_pretrained(best_adapter_dir)

        (OUTPUT_DIR / "best_epoch.json").write_text(
            json.dumps(record, indent=2),
            encoding="utf-8",
        )

        print(
            f"Saved best adapter from epoch {epoch}.",
            flush=True,
        )

    gc.collect()
    torch.cuda.empty_cache()


# ---------------- FINAL EVALUATION ----------------

print("\nLoading the best adapter for final evaluation...", flush=True)

del model
gc.collect()
torch.cuda.empty_cache()

base_model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
)

base_model.config.use_cache = True

model = PeftModel.from_pretrained(
    base_model,
    best_adapter_dir,
).to(DEVICE)

model.eval()

full_val_accuracy, full_val_predictions = evaluate(
    valid_items,
    "FULL validation",
)

(OUTPUT_DIR / "validation_predictions.json").write_text(
    json.dumps(full_val_predictions, indent=2),
    encoding="utf-8",
)

test_accuracy, test_predictions = evaluate(
    test_items,
    "FINAL test",
)

(OUTPUT_DIR / "test_predictions.json").write_text(
    json.dumps(test_predictions, indent=2),
    encoding="utf-8",
)

test_correct = sum(
    row["predicted"] == row["true"]
    for row in test_predictions
)

summary = {
    "model": MODEL_ID,
    "best_epoch": best_epoch,
    "best_validation_sample_accuracy": best_validation_accuracy,
    "full_validation_accuracy": full_val_accuracy,
    "test_accuracy": test_accuracy,
    "test_correct": test_correct,
    "test_total": len(test_predictions),
    "classes": CLASSES,
    "note": (
        "Accuracy is exact generated-label match. The validation "
        "sample selects the checkpoint; test is evaluated after "
        "training. Improvement over the base model is not guaranteed."
    ),
}

(OUTPUT_DIR / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

print("\n========== SMOLVLM2 FINAL RESULTS ==========")
print(f"Best epoch: {best_epoch}")
print(
    f"Best validation sample accuracy: "
    f"{best_validation_accuracy * 100:.2f}%"
)
print(f"Full validation accuracy: {full_val_accuracy * 100:.2f}%")
print(
    f"Test accuracy: {test_accuracy * 100:.2f}% "
    f"({test_correct}/{len(test_items)})"
)
print("Results saved to:", OUTPUT_DIR.resolve())
print(
    f"Elapsed time: {(time.time() - start_time) / 60:.1f} minutes"
)
