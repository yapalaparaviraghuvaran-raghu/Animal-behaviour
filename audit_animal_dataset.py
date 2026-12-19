"""
Audit processed_dataset before training.
Run from AnimalBehaviorProject root:
    python audit_animal_dataset.py

Read-only with respect to the dataset. Reports are written to outputs/dataset_audit/.
Checks CSV schema, missing/corrupt images, class counts, image dimensions/modes,
exact duplicate hashes, near-duplicate image pairs, and likely video-frame groups
appearing in multiple splits.
"""
import csv, hashlib, json, re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
import imagehash

ROOT = Path("processed_dataset")
OUT = Path("outputs/dataset_audit")
OUT.mkdir(parents=True, exist_ok=True)
SPLITS = ("train", "valid", "test")
REQUIRED_COLUMNS = {"filename", "label"}

records = []
problems = []
split_counts = {}
class_counts = {}
image_sizes = Counter()
image_modes = Counter()
image_formats = Counter()
exact_hashes = defaultdict(list)
video_groups = defaultdict(set)

def likely_video_group(filename):
    # Roboflow-style extracted video frame: source.mp4-0008_jpg.rf.<hash>.jpg
    return re.sub(r"-\d{4}_jpg\.rf\.[0-9a-f]+\.jpg$", "-FRAME", filename, flags=re.I)

for split in SPLITS:
    folder = ROOT / split
    csv_path = folder / "labels.csv"
    if not csv_path.is_file():
        problems.append({"type": "missing_csv", "path": str(csv_path)})
        continue

    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = set(reader.fieldnames or [])
        if not REQUIRED_COLUMNS.issubset(columns):
            problems.append({
                "type": "bad_csv_columns", "split": split,
                "columns": sorted(columns),
                "required": sorted(REQUIRED_COLUMNS)
            })
            continue
        rows = list(reader)

    counts = Counter()
    found = 0
    for row_num, row in enumerate(rows, start=2):
        filename = (row.get("filename") or "").strip()
        label = (row.get("label") or "").strip()
        if not filename or not label:
            problems.append({"type": "empty_filename_or_label", "split": split, "row": row_num})
            continue
        counts[label] += 1
        path = folder / filename
        if not path.is_file():
            problems.append({"type": "missing_image", "split": split, "filename": filename})
            continue
        found += 1
        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                fmt = im.format
                mode = im.mode
                size = im.size
                rgb = im.convert("RGB")
            image_sizes[f"{size[0]}x{size[1]}"] += 1
            image_modes[mode] += 1
            image_formats[str(fmt)] += 1
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            exact_hashes[digest].append((split, filename, label))
            ph = imagehash.phash(rgb)
            group = likely_video_group(filename)
            video_groups[group].add(split)
            records.append({
                "split": split, "filename": filename, "label": label,
                "path": str(path), "width": size[0], "height": size[1],
                "mode": mode, "format": fmt, "sha256": digest,
                "phash": str(ph), "video_group_guess": group
            })
        except Exception as e:
            problems.append({"type": "unreadable_image", "split": split, "filename": filename, "error": str(e)})

    split_counts[split] = {"csv_rows": len(rows), "images_found": found, "class_counts": dict(counts)}
    class_counts[split] = counts

# Cross-split exact duplicates
exact_cross = []
for digest, entries in exact_hashes.items():
    if len({e[0] for e in entries}) > 1:
        exact_cross.append({"sha256": digest, "entries": [
            {"split": s, "filename": n, "label": l} for s, n, l in entries
        ]})

# Cross-split near duplicates, using pHash Hamming distance <= 4
near_cross = []
for i, a in enumerate(records):
    ha = imagehash.hex_to_hash(a["phash"])
    for b in records[i + 1:]:
        if a["split"] == b["split"]:
            continue
        hb = imagehash.hex_to_hash(b["phash"])
        dist = ha - hb
        if dist <= 4:
            near_cross.append({
                "distance": int(dist),
                "a_split": a["split"], "a_filename": a["filename"], "a_label": a["label"],
                "b_split": b["split"], "b_filename": b["filename"], "b_label": b["label"],
                "same_label": a["label"] == b["label"]
            })

shared_video_groups = [
    {"group_guess": group, "splits": sorted(splits)}
    for group, splits in video_groups.items() if len(splits) > 1
]

# Class labels expected for this project; report rather than fail if data differs.
expected = {"Eating", "Walking", "Resting", "Aggressive", "Attacking"}
all_labels = set()
for counts in class_counts.values():
    all_labels.update(counts.keys())

summary = {
    "dataset_root": str(ROOT.resolve()),
    "splits": split_counts,
    "total_images_readable": len(records),
    "expected_classes": sorted(expected),
    "observed_classes": sorted(all_labels),
    "missing_expected_classes": sorted(expected - all_labels),
    "unexpected_classes": sorted(all_labels - expected),
    "image_dimensions_top": image_sizes.most_common(20),
    "image_modes": dict(image_modes),
    "image_formats": dict(image_formats),
    "problems_count": len(problems),
    "problems": problems,
    "exact_duplicate_groups_cross_split": len(exact_cross),
    "exact_cross_split_examples": exact_cross[:100],
    "near_duplicate_cross_split_pairs_phash_le_4": len(near_cross),
    "near_duplicate_examples": near_cross[:250],
    "likely_video_groups_in_multiple_splits": len(shared_video_groups),
    "shared_video_group_examples": shared_video_groups[:250],
    "important_note": "pHash and filename-based video-group matches are candidates for review, not proof of leakage. Confirm source videos/frames before changing splits."
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
with (OUT / "near_duplicate_pairs.csv").open("w", encoding="utf-8", newline="") as f:
    fields = ["distance","a_split","a_filename","a_label","b_split","b_filename","b_label","same_label"]
    w = csv.DictWriter(f, fieldnames=fields)
   
# Save audit records to CSV
from pathlib import Path

OUTPUT_DIR = Path("outputs") / "dataset_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_csv = OUTPUT_DIR / "dataset_audit.csv"

# Automatically include every field found in the records, including "path"
fieldnames = list(dict.fromkeys(
    key
    for record in records
    for key in record.keys()
))

with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
    if fieldnames:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)

print(f"\nAudit CSV saved to: {output_csv}")

print("=== DATASET AUDIT SUMMARY ===")
print("Readable images:", len(records))
for split, info in split_counts.items():
    print(f"{split}: rows={info['csv_rows']}, readable={info['images_found']}, classes={info['class_counts']}")
print("Observed classes:", sorted(all_labels))
print("Missing/unreadable/CSV issues:", len(problems))
print("Cross-split exact duplicate groups:", len(exact_cross))
print("Cross-split near-duplicate pairs (pHash distance <= 4):", len(near_cross))
print("Likely video groups appearing in multiple splits:", len(shared_video_groups))
print("Most common image dimensions:", image_sizes.most_common(10))
print("Image modes:", dict(image_modes))
print("Image formats:", dict(image_formats))
print("Full report:", (OUT / "summary.json").resolve())
print("Near-duplicate CSV:", (OUT / "near_duplicate_pairs.csv").resolve())
print("Image inventory:", (OUT / "image_inventory.csv").resolve())
