
import csv
import json
import random
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import LoraConfig, get_peft_model


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_ID = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"

ROOT = Path("processed_dataset")
OUTPUT = Path("outputs/llava_onevision_50epochs")

MAX_EPOCHS = 50
PATIENCE = 50
ACCUMULATION_STEPS = 4
LEARNING_RATE = 1e-4
IMAGE_SIZE = 224

TRAIN_IMAGES_PER_CLASS = 40
VALIDATION_IMAGES_PER_CLASS = 15
VALIDATION_INTERVAL = 5

SEED = 42

CLASSES = [
    "Eating",
    "Walking",
    "Resting",
    "Aggressive",
    "Attacking",
]

QUESTION = (
    "Classify the animal's behavior in this image. "
    "Choose exactly one label from: Eating, Walking, Resting, "
    "Aggressive, Attacking. Reply with only the label."
)

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
else:
    raise RuntimeError(
        "CUDA GPU not detected. Check your PyTorch installation."
    )

device = torch.device("cuda")
dtype = torch.float16

OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("LLaVA-OneVision FAST PILOT")
print("=" * 60)
print("GPU:", torch.cuda.get_device_name(0))
print("Image size:", IMAGE_SIZE)
print("Maximum epochs:", MAX_EPOCHS)
print("Training images per class:", TRAIN_IMAGES_PER_CLASS)
print("Validation images per class:", VALIDATION_IMAGES_PER_CLASS)
print("Validation interval:", VALIDATION_INTERVAL, "epochs")


# ============================================================
# LOAD PROCESSOR AND MODEL
# ============================================================

print("\nLoading processor...")
processor = AutoProcessor.from_pretrained(MODEL_ID)

print("Loading model...")
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    dtype=dtype,
    low_cpu_mem_usage=True,
    attn_implementation="sdpa",
)

model.to(device)
model.config.use_cache = False
model.gradient_checkpointing_enable()

if hasattr(model, "enable_input_require_grads"):
    model.enable_input_require_grads()

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE,
)


# ============================================================
# LOAD DATASET
# ============================================================

def read_split(split):
    labels_path = ROOT / split / "labels.csv"

    with labels_path.open(
        encoding="utf-8-sig",
        newline="",
    ) as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        row["label"] = row["label"].strip()

        if row["label"] not in CLASSES:
            raise ValueError(
                f"Unexpected class {row['label']!r} in {split}"
            )

        row["image_path"] = ROOT / split / row["filename"]

        if not row["image_path"].is_file():
            raise FileNotFoundError(row["image_path"])

    return rows


def balanced_sample(rows, per_class, seed):
    rng = random.Random(seed)
    selected = []

    for label in CLASSES:
        class_rows = [
            row for row in rows
            if row["label"] == label
        ]

        if not class_rows:
            raise ValueError(
                f"No images found for class {label!r}"
            )

        count = min(per_class, len(class_rows))
        selected.extend(rng.sample(class_rows, count))

    rng.shuffle(selected)
    return selected


all_train_rows = read_split("train")
all_valid_rows = read_split("valid")

# Load and verify the test split, but never use it for training
# or checkpoint selection.
test_rows = read_split("test")

train_rows = balanced_sample(
    all_train_rows,
    TRAIN_IMAGES_PER_CLASS,
    SEED,
)

valid_rows = balanced_sample(
    all_valid_rows,
    VALIDATION_IMAGES_PER_CLASS,
    SEED + 1,
)

print("\nDataset summary")
print("Full training set:", len(all_train_rows))
print("Pilot training set:", len(train_rows))
print("Full validation set:", len(all_valid_rows))
print("Pilot validation set:", len(valid_rows))
print("Held-out test set:", len(test_rows))

for label in CLASSES:
    train_count = sum(
        row["label"] == label for row in train_rows
    )
    valid_count = sum(
        row["label"] == label for row in valid_rows
    )
    print(
        f"{label:12s} train={train_count:3d}, "
        f"validation={valid_count:3d}"
    )


# ============================================================
# IMAGE AND MESSAGE PREPARATION
# ============================================================

def prepare_image(row):
    with Image.open(row["image_path"]) as im:
        image = im.convert("RGB")
        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BICUBIC,
        )

    return image


def make_messages(label=None):
    user_message = {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": QUESTION},
        ],
    }

    messages = [user_message]

    if label is not None:
        messages.append({
            "role": "assistant",
            "content": [
                {"type": "text", "text": label}
            ],
        })

    return messages


PROMPT_TEXT = processor.apply_chat_template(
    make_messages(),
    tokenize=False,
    add_generation_prompt=True,
)
FULL_TEXT_BY_LABEL = {
    label: processor.apply_chat_template(
        make_messages(label),
        tokenize=False,
        add_generation_prompt=False,
    )
    for label in CLASSES
}


def move_batch(batch):
    moved = {}

    for key, value in batch.items():
        if not torch.is_tensor(value):
            moved[key] = value
        elif value.is_floating_point():
            moved[key] = value.to(
                device=device,
                dtype=dtype,
            )
        else:
            moved[key] = value.to(device)

    return moved


# ============================================================
# TRAINING EXAMPLE ENCODING
# ============================================================

def encode_training_row(row):
    image = prepare_image(row)
    full_text = FULL_TEXT_BY_LABEL[row["label"]]

    # Process the prompt and full conversation with the same image.
    inputs = processor(
        text=full_text,
        images=image,
        return_tensors="pt",
    )

    prompt_inputs = processor(
        text=PROMPT_TEXT,
        images=image,
        return_tensors="pt",
    )

    labels = inputs["input_ids"].clone()

    prompt_length = prompt_inputs["input_ids"].shape[1]

    # Ignore prompt tokens; train on the assistant answer.
    labels[:, :min(prompt_length, labels.shape[1])] = -100

    if "attention_mask" in inputs:
        labels[inputs["attention_mask"] == 0] = -100

    # Safety check: do not train on an empty target.
    if not (labels != -100).any():
        raise RuntimeError(
            f"No supervised answer tokens for {row['filename']}"
        )

    inputs = move_batch(inputs)
    inputs["labels"] = labels.to(device)

    return inputs


# ============================================================
# PREDICTION AND VALIDATION
# ============================================================

def predict(row):
    image = prepare_image(row)

    inputs = processor(
        text=PROMPT_TEXT,
        images=image,
        return_tensors="pt",
    )

    inputs = move_batch(inputs)

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=8,
            do_sample=False,
        )

    generated_tokens = output[
        0,
        inputs["input_ids"].shape[1]:,
    ]

    answer = processor.tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()

    normalized = answer.lower().strip(
        " .,:;!\\n\\t"
    )

    # Prefer an exact class match.
    for label in CLASSES:
        if normalized == label.lower():
            return label

    # Fallback for answers that include extra text.
    for label in CLASSES:
        if label.lower() in normalized:
            return label

    return "UNKNOWN"


def validate(rows):
    model.eval()

    correct = 0
    predictions = []

    for row in tqdm(
        rows,
        desc="Validation",
        leave=False,
    ):
        predicted = predict(row)

        predictions.append({
            "filename": row["filename"],
            "true": row["label"],
            "predicted": predicted,
        })

        correct += int(predicted == row["label"])

    accuracy = correct / len(rows)

    return accuracy, predictions


# ============================================================
# TRAINING LOOP
# ============================================================

best_accuracy = -1.0
epochs_without_improvement = 0

history_path = OUTPUT / "history.jsonl"

print("\nStarting fast pilot training...")

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()

    random.shuffle(train_rows)

    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    optimizer.zero_grad(set_to_none=True)

    progress = tqdm(
        train_rows,
        desc=f"Epoch {epoch}/{MAX_EPOCHS}",
    )

    for index, row in enumerate(progress, start=1):
        inputs = encode_training_row(row)

        result = model(**inputs)
        loss = result.loss

        total_loss.add_(loss.detach().float())

        (loss / ACCUMULATION_STEPS).backward()

        if (
            index % ACCUMULATION_STEPS == 0
            or index == len(train_rows)
        ):
            torch.nn.utils.clip_grad_norm_(
                [
                    p for p in model.parameters()
                    if p.requires_grad
                ],
                max_norm=1.0,
            )

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        del inputs, result, loss

    average_loss = (total_loss / len(train_rows)).item()

    print(f"\nEpoch {epoch}: training loss={average_loss:.4f}")

    should_validate = (
        epoch == 1
        or epoch % VALIDATION_INTERVAL == 0
        or epoch == MAX_EPOCHS
    )
    val_accuracy = None
    val_predictions = None
    if should_validate:
        val_accuracy, val_predictions = validate(valid_rows)

    record = {
        "epoch": epoch,
        "train_loss": average_loss,
        "validation_accuracy": val_accuracy,
        "validation_performed": should_validate,
        "training_images": len(train_rows),
        "validation_images": len(valid_rows),
    }

    with history_path.open(
        "a",
        encoding="utf-8",
    ) as f:
        f.write(json.dumps(record) + "\n")

    print(f"Epoch {epoch}: train_loss={average_loss:.4f}", end="")
    if val_accuracy is not None:
        print(f", pilot_validation_accuracy={val_accuracy:.2%}")
    else:
        print(", validation skipped")

    if val_accuracy is not None and val_accuracy > best_accuracy:
        best_accuracy = val_accuracy
        epochs_without_improvement = 0

        best_dir = OUTPUT / "best_adapter"
        model.save_pretrained(best_dir)
        processor.save_pretrained(best_dir)

        predictions_path = (
            OUTPUT / "best_pilot_validation_predictions.json"
        )

        with predictions_path.open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                val_predictions,
                f,
                indent=2,
            )

        print(f"Saved best adapter: {best_dir}")

    elif val_accuracy is not None:
        epochs_without_improvement += 1

        print(
            "No validation improvement: "
            f"{epochs_without_improvement}/{PATIENCE}"
        )

    if epochs_without_improvement >= PATIENCE:
        print("Early stopping: validation did not improve.")
        break


# ============================================================
# FINISH
# ============================================================

print("\n" + "=" * 60)
print("FAST PILOT FINISHED")
print("=" * 60)
print(f"Best pilot validation accuracy: {best_accuracy:.2%}")
print("Best adapter:", OUTPUT / "best_adapter")
print("Training history:", history_path)
print(
    "The full test set was not used for training "
    "or checkpoint selection."
)
print(
    "Note: this is a pilot result, not the final "
    "full-validation or test accuracy."
)
