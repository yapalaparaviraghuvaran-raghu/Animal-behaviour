
import csv
import json
import re
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
TEST_DIR = Path("processed_dataset/test")
OUT_DIR = Path("outputs/smolvlm2_base_accuracy")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 512

PROMPT = (
    "Classify the animal's visible behavior in this image. "
    "Choose exactly one label: Eating, Walking, Resting, Aggressive, Attacking. "
    "Return only the label."
)

print("Device:", DEVICE)
if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
).to(DEVICE)
model.eval()

with (TEST_DIR / "labels.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    rows = list(csv.DictReader(f))

results = []
correct = 0
unknown = 0
start = time.time()

for i, row in enumerate(rows, 1):
    true_label = row["label"].strip()
    image_path = TEST_DIR / row["filename"].strip()

    if true_label not in CLASSES or not image_path.is_file():
        continue

    with Image.open(image_path) as im:
        image = im.convert("RGB")

    messages = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": PROMPT},
        ],
    }]

    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=prompt,
        images=[image],
        return_tensors="pt",
    )
    inputs = {
        k: v.to(DEVICE) if torch.is_tensor(v) else v
        for k, v in inputs.items()
    }

    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=24,
            do_sample=False,
        )

    prompt_len = inputs["input_ids"].shape[1]
    answer = processor.batch_decode(
        generated[:, prompt_len:],
        skip_special_tokens=True,
    )[0].strip()

    # Match a whole class name, not a partial word.
    predicted = "UNKNOWN"
    for cls in CLASSES:
        if re.search(r"\b" + re.escape(cls) + r"\b",
                      answer, flags=re.IGNORECASE):
            predicted = cls
            break

    is_correct = predicted == true_label
    correct += int(is_correct)
    unknown += int(predicted == "UNKNOWN")

    results.append({
        "filename": image_path.name,
        "true": true_label,
        "predicted": predicted,
        "raw_output": answer,
        "correct": is_correct,
    })

    if i % 25 == 0 or i == len(rows):
        accuracy = 100 * correct / len(results)
        print(
            f"{i}/{len(rows)} processed | "
            f"accuracy={accuracy:.2f}% | unknown={unknown}",
            flush=True,
        )

total = len(results)
accuracy = 100 * correct / total if total else 0.0

(OUT_DIR / "predictions.json").write_text(
    json.dumps(results, indent=2), encoding="utf-8"
)

summary = {
    "model": MODEL_ID,
    "evaluated_images": total,
    "correct": correct,
    "accuracy_percent": accuracy,
    "unknown_predictions": unknown,
    "elapsed_minutes": (time.time() - start) / 60,
    "note": "Base model zero-shot classification; no training performed.",
}

(OUT_DIR / "summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)

print("\n=== SMOLVLM2 BASE CLASSIFICATION ACCURACY ===")
print(f"Correct: {correct}/{total}")
print(f"Accuracy: {accuracy:.2f}%")
print(f"Unknown predictions: {unknown}")
print("Saved results:", OUT_DIR.resolve())
