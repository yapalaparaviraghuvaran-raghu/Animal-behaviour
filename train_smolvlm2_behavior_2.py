"""
SmolVLM2-500M LoRA fine-tuning for AnimalBehaviorProject.
Run from the project root:
    python train_smolvlm2_behavior.py

Reads processed_dataset/{train,valid,test}/labels.csv and image files.
Saves only new artifacts under outputs/smolvlm2_behavior; does not modify ConvNeXt or LLaVA files.
"""
import csv, json, random, re, time
from pathlib import Path

import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
ROOT = Path("processed_dataset")
OUT = Path("outputs/smolvlm2_behavior")
OUT.mkdir(parents=True, exist_ok=True)
EPOCHS = 5
LR = 1e-4
MAX_NEW_TOKENS = 8
VAL_SUBSET_PER_EPOCH = 100
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROMPT = (
    "Classify the animal's visible behavior in this image. "
    "Choose exactly one label from this list: Eating, Walking, Resting, Aggressive, Attacking. "
    "Return only the label, with no explanation."
)
CLASS_ORDER = ["Eating", "Walking", "Resting", "Aggressive", "Attacking"]

random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def read_split(split):
    folder = ROOT / split
    csv_path = folder / "labels.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing {csv_path}. Run from the AnimalBehaviorProject root.")
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    items = []
    for row in rows:
        name = row["filename"].strip()
        label = row["label"].strip()
        path = folder / name
        if path.is_file() and label in CLASS_ORDER:
            items.append((path, label))
    if not items:
        raise RuntimeError(f"No supported images found in {folder}")
    return items

train_items = read_split("train")
valid_items = read_split("valid")
test_items = read_split("test")

print("Device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
print("Model:", MODEL_ID)
print(f"Images: train={len(train_items)}, valid={len(valid_items)}, test={len(test_items)}")
print("Training plan: LoRA, 5 epochs, batch size 1, gradient accumulation 4.")
print("Note: validation is sampled during training; final full validation and test are reported at the end.")

processor = AutoProcessor.from_pretrained(MODEL_ID)
# Limit image tiling to a single 512px image where supported, to fit a 6 GB GPU.
try:
    processor.image_processor.size = {"longest_edge": 512}
except Exception:
    pass
try:
    processor.image_processor.max_image_size = {"longest_edge": 512}
except Exception:
    pass

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32,
    low_cpu_mem_usage=True,
)
model.config.use_cache = False
try:
    model.gradient_checkpointing_enable()
except Exception as e:
    print("Gradient checkpointing not enabled:", e)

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
    lr=LR,
    weight_decay=0.01,
)
scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")

def move_inputs(batch):
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(DEVICE)
        else:
            moved[key] = value
    return moved

def make_user_messages():
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]

def encode_training_example(image, label):
    user_messages = make_user_messages()
    prompt_text = processor.apply_chat_template(
        user_messages, tokenize=False, add_generation_prompt=True
    )
    full_messages = user_messages + [{"role": "assistant", "content": label}]
    full_text = processor.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )
    prompt_batch = processor(text=prompt_text, images=[image], return_tensors="pt")
    full_batch = processor(text=full_text, images=[image], return_tensors="pt")
    labels = full_batch["input_ids"].clone()
    prompt_len = prompt_batch["input_ids"].shape[1]
    labels[:, :prompt_len] = -100
    if "attention_mask" in full_batch:
        labels[full_batch["attention_mask"] == 0] = -100
    if not (labels != -100).any():
        raise RuntimeError("No assistant target tokens were left after masking. Check processor chat template.")
    full_batch["labels"] = labels
    return move_inputs(full_batch)

def predict_one(image):
    user_messages = make_user_messages()
    prompt_text = processor.apply_chat_template(
        user_messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=prompt_text, images=[image], return_tensors="pt")
    inputs = move_inputs(inputs)
    with torch.inference_mode():
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
    prompt_len = inputs["input_ids"].shape[1]
    answer = processor.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)[0].strip()
    # Match a whole class name only; labels are deliberately short.
    for cls in CLASS_ORDER:
        if re.search(r"\b" + re.escape(cls) + r"\b", answer, flags=re.IGNORECASE):
            return cls, answer
    return "UNKNOWN", answer

def evaluate(items, title, max_items=None):
    model.eval()
    chosen = items if max_items is None else items[:max_items]
    correct = 0
    predictions = []
    for i, (path, truth) in enumerate(chosen, 1):
        with Image.open(path) as im:
            image = im.convert("RGB").resize((512, 512))
        pred, raw = predict_one(image)
        correct += int(pred == truth)
        predictions.append({
            "filename": path.name, "true": truth, "predicted": pred, "raw_output": raw
        })
        if i % 25 == 0 or i == len(chosen):
            print(f"  {title}: {i}/{len(chosen)} checked; accuracy={correct/i*100:.2f}%", flush=True)
    acc = correct / max(1, len(chosen))
    return acc, predictions

# Use the SAME validation subset every epoch so scores are comparable.
val_sample = valid_items.copy()
random.Random(SEED).shuffle(val_sample)
val_sample = val_sample[:min(VAL_SUBSET_PER_EPOCH, len(val_sample))]

history_path = OUT / "history.jsonl"
history_path.write_text("", encoding="utf-8")
best_val = -1.0
best_epoch = 0
best_dir = OUT / "best_adapter"
start = time.time()

for epoch in range(1, EPOCHS + 1):
    model.train()
    indices = list(range(len(train_items)))
    random.shuffle(indices)
    total_loss = 0.0
    step_count = 0
    optimizer.zero_grad(set_to_none=True)
    epoch_start = time.time()
    for n, idx in enumerate(indices, 1):
        path, label = train_items[idx]
        with Image.open(path) as im:
            image = im.convert("RGB").resize((512, 512))
        batch = encode_training_example(image, label)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            outputs = model(**batch)
            loss = outputs.loss / 4.0
        scaler.scale(loss).backward()
        if n % 4 == 0 or n == len(indices):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step_count += 1
        total_loss += float(loss.detach().item()) * 4.0
        if n % 50 == 0 or n == len(indices):
            print(f"Epoch {epoch}/{EPOCHS}: trained {n}/{len(indices)} images; avg loss={total_loss/n:.4f}", flush=True)
        del batch, outputs, loss
    avg_loss = total_loss / max(1, len(train_items))
    val_acc, val_preds = evaluate(val_sample, f"epoch {epoch} fixed validation sample")
    record = {"epoch": epoch, "train_loss": avg_loss, "validation_sample_accuracy": val_acc,
              "seconds": time.time() - epoch_start}
    with history_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"Epoch {epoch} complete: train loss={avg_loss:.4f}; validation sample accuracy={val_acc*100:.2f}%; time={(time.time()-epoch_start)/60:.1f} min", flush=True)
    if val_acc > best_val:
        best_val = val_acc
        best_epoch = epoch
        model.save_pretrained(best_dir)
        processor.save_pretrained(best_dir)
        (OUT / "best_epoch.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"  Saved best adapter from epoch {epoch}.", flush=True)
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

# Reload best adapter before full final evaluation.
from peft import PeftModel
del model
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()
base = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32,
    low_cpu_mem_usage=True,
)
base.config.use_cache = True
model = PeftModel.from_pretrained(base, best_dir).to(DEVICE)
model.eval()

# Evaluate full validation first; test is held out and evaluated once.
full_val_acc, full_val_preds = evaluate(valid_items, "FULL validation")
(OUT / "validation_predictions.json").write_text(json.dumps(full_val_preds, indent=2), encoding="utf-8")
test_acc, test_preds = evaluate(test_items, "FINAL test")
(OUT / "test_predictions.json").write_text(json.dumps(test_preds, indent=2), encoding="utf-8")
summary = {
    "model": MODEL_ID,
    "best_epoch_by_validation_sample": best_epoch,
    "best_validation_sample_accuracy": best_val,
    "full_validation_accuracy": full_val_acc,
    "test_accuracy": test_acc,
    "test_correct": sum(p["predicted"] == p["true"] for p in test_preds),
    "test_total": len(test_preds),
    "classes": CLASS_ORDER,
    "note": "Accuracy is exact label-match on generated answers. Validation during epochs uses a sample; final validation and test use all split images."
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("\n=== SMOLVLM2 FINAL RESULTS ===")
print(f"Best epoch (sampled validation): {best_epoch}")
print(f"Best validation sample accuracy: {best_val*100:.2f}%")
print(f"Full validation accuracy: {full_val_acc*100:.2f}%")
print(f"Test accuracy: {test_acc*100:.2f}% ({summary['test_correct']}/{summary['test_total']})")
print("Results and adapter saved under:", OUT.resolve())
print(f"Elapsed time: {(time.time()-start)/60:.1f} minutes")
