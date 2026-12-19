
import os, csv, time, torch
from pathlib import Path
from PIL import Image
from transformers import pipeline

ROOT = Path("processed_dataset")
TEST = ROOT / "test"
CSV_PATH = TEST / "labels.csv"
OUT = Path("quick_model_comparison.csv")

# Read the existing test labels
with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

print("CSV columns:", list(rows[0].keys()) if rows else "EMPTY")
print("Test rows:", len(rows))
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# Update these two names only if your CSV uses different column names.
filename_col = "filename"
label_col = "label"

rows = rows[:20]
models = [
    ("LLaVA-OneVision", "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"),
    ("Qwen2.5-VL", "Qwen/Qwen2.5-VL-3B-Instruct"),
]

results = []

for display_name, model_id in models:
    print(f"\nLoading {display_name}: {model_id}")
    try:
        clf = pipeline(
            "image-text-to-text",
            model=model_id,
            device_map="auto",
            torch_dtype=torch.float16,
        )
    except Exception as e:
        print(f"Could not load {display_name}: {e}")
        results.append({
            "model": display_name,
            "evaluated": 0,
            "correct": 0,
            "accuracy_percent": "",
            "error": str(e)[:300],
        })
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        continue

    correct = 0
    evaluated = 0

    for row in rows:
        img_path = TEST / row[filename_col]
        if not img_path.exists():
            # Also support class-subfolder image paths
            candidates = list(TEST.rglob(Path(row[filename_col]).name))
            if not candidates:
                print("Image not found:", row[filename_col])
                continue
            img_path = candidates[0]

        try:
            image = Image.open(img_path).convert("RGB")
            prompt = (
                "Classify the animal's behavior as exactly one of: "
                "Eating, Walking, Resting, Aggressive, Attacking. "
                "Return only the class name."
            )
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }]
            response = clf(text=messages, max_new_tokens=24)
            generated = str(response[0].get("generated_text", response))
            if isinstance(response[0].get("generated_text"), list):
                generated = str(response[0]["generated_text"][-1].get("content", ""))

            pred = next(
                (c for c in ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]
                 if c.lower() in generated.lower()),
                ""
            )
            truth = row[label_col].strip()
            evaluated += 1
            correct += int(pred.lower() == truth.lower())
            print(f"{evaluated}/20 | true={truth} | predicted={pred or generated[:70]}")

        except Exception as e:
            print("Image inference failed:", row[filename_col], str(e)[:160])

    accuracy = 100 * correct / evaluated if evaluated else 0
    results.append({
        "model": display_name,
        "evaluated": evaluated,
        "correct": correct,
        "accuracy_percent": round(accuracy, 2),
        "error": "",
    })
    print(f"{display_name}: {correct}/{evaluated} = {accuracy:.2f}%")

    del clf
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

with open(OUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=["model", "evaluated", "correct", "accuracy_percent", "error"]
    )
    writer.writeheader()
    writer.writerows(results)

print("\nSaved results to:", OUT.resolve())
