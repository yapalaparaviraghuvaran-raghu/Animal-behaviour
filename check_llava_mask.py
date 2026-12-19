import csv
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor

MODEL_ID = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
ROOT = Path("processed_dataset")
CLASSES = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]

with open(ROOT / "train" / "labels.csv", encoding="utf-8-sig", newline="") as f:
    row = next(csv.DictReader(f))

image_path = ROOT / "train" / row["filename"]
with Image.open(image_path) as im:
    image = im.convert("RGB").resize((336, 336))

question = (
    "Classify the animal's behavior in this image. "
    "Choose exactly one label from: Eating, Walking, Resting, "
    "Aggressive, Attacking. Reply with only the label."
)


def messages(label=None):
    result = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": question},
        ],
    }]

    if label is not None:
        result.append({
            "role": "assistant",
            "content": [
                {"type": "text", "text": label}
            ],
        })

    return result

print("Loading processor...")
processor = AutoProcessor.from_pretrained(MODEL_ID)

prompt = processor.apply_chat_template(
    messages(),
    tokenize=False,
    add_generation_prompt=True,
)
full = processor.apply_chat_template(
    messages(row["label"]),
    tokenize=False,
    add_generation_prompt=False,
)

prompt_inputs = processor(
    text=prompt, images=image, return_tensors="pt"
)
full_inputs = processor(
    text=full, images=image, return_tensors="pt"
)

labels = full_inputs["input_ids"].clone()
prompt_length = prompt_inputs["input_ids"].shape[1]
labels[:, :min(prompt_length, labels.shape[1])] = -100

if "attention_mask" in full_inputs:
    labels[full_inputs["attention_mask"] == 0] = -100

valid = labels[0][labels[0] != -100]

print("Example class:", row["label"])
print("Prompt token length:", prompt_length)
print("Full sequence length:", full_inputs["input_ids"].shape[1])
print("Supervised answer tokens:", len(valid))
print("Supervised text:", processor.tokenizer.decode(valid))
print("MASK CHECK COMPLETE")