
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
IMAGE_PATH = None  # Automatically use the first test image below.

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load the first test image.
import csv
from pathlib import Path

test_dir = Path("processed_dataset/test")
with (test_dir / "labels.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    first_row = next(csv.DictReader(f))

image_path = test_dir / first_row["filename"]
image = Image.open(image_path).convert("RGB")

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    dtype=torch.float16 if device == "cuda" else torch.float32,
).to(device)

model.eval()

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": image},
        {
            "type": "text",
            "text": (
                "Describe the animal's visible behavior in one short sentence."
            ),
        },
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
    key: value.to(device) if torch.is_tensor(value) else value
    for key, value in inputs.items()
}

with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=40,
        do_sample=False,
    )

prompt_len = inputs["input_ids"].shape[1]
print("Input token count:", prompt_len)
print("Output token count:", output.shape[1])
print(
    "Generated answer:",
    repr(
        processor.batch_decode(
            output[:, prompt_len:],
            skip_special_tokens=True,
        )[0]
    ),
)
