"""Probable defect type, computed only AFTER the anomaly detector raised an alarm.

Detection stays one-class (normal images only). Naming the defect is a separate step that
needs labelled examples: the crop around the predicted mask is described by ResNet18
(layer2 + layer3) and compared (cosine similarity, k nearest neighbours) with reference
crops of each defect type. Half of the labelled test defects are references, the other
half measures the accuracy. The detector, its threshold and its metrics are unchanged.

Build and evaluate:  python defect_type.py --category bottle
"""
import argparse
import base64
import json
from functools import lru_cache
from io import BytesIO

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from benchmark import CATEGORIES, MEAN, OUT, SEED, STD, category_path, make_model

FOLDER = OUT / "defect_type"
CROP = 128
K = 3              # neighbours averaged per type
MIN_MARGIN = 0.01  # below this gap between the two best types: "uncertain" (design choice)
NAMES = {"broken_large": "Cassure large", "broken_small": "Petite cassure",
         "contamination": "Contamination"}
# images shown during the demonstration: never used as references
DEMO = {"broken_large/000.png", "contamination/004.png"}


def label_name(kind):
    return NAMES.get(kind, kind.replace("_", " ").capitalize())


@lru_cache(maxsize=1)
def extractor():
    model = make_model("PatchCore")
    model.eval()
    return model.feature_extractor


@torch.inference_mode()
def embed(rgb, mask):
    """rgb: uint8 HxWx3, mask: bool HxW (not empty). Returns a unit vector."""
    rows, cols = np.nonzero(mask)
    side = int(max(48, 1.5 * max(np.ptp(rows) + 1, np.ptp(cols) + 1)))
    cy, cx = (rows.min() + rows.max()) // 2, (cols.min() + cols.max()) // 2
    box = (int(cx - side // 2), int(cy - side // 2), int(cx - side // 2) + side, int(cy - side // 2) + side)
    crop = Image.fromarray(rgb).crop(box).resize((CROP, CROP), Image.Resampling.LANCZOS)
    x = torch.from_numpy(np.array(crop)).permute(2, 0, 1)[None].float() / 255
    features = extractor()((x - MEAN) / STD)
    parts = [F.normalize(f.mean((2, 3)), dim=1) for f in features.values()]
    return F.normalize(torch.cat(parts, 1), dim=1)[0]


def type_scores(vector, bank, labels):
    similarity = bank @ vector
    result = {}
    for kind in sorted(set(labels)):
        values = similarity[torch.tensor([label == kind for label in labels])]
        result[kind] = float(values.topk(min(K, len(values))).values.mean())
    return sorted(result.items(), key=lambda item: item[1], reverse=True)


def decide(ranking, floor):
    kind, best = ranking[0]
    margin = best - ranking[1][1] if len(ranking) > 1 else 1.0
    certain = best >= floor and margin >= MIN_MARGIN
    # a type is always named; "certain" only tells how much to trust it
    return dict(type=kind, certain=bool(certain), label=label_name(kind),
                similarity=round(best, 4), margin=round(margin, 4))


@lru_cache(maxsize=8)
def load_references(category):
    path = FOLDER / f"{category}.pt"
    return torch.load(path, map_location="cpu", weights_only=True) if path.is_file() else None


def predict(category, rgb, mask):
    """None when no reference file exists for the category or the mask is empty."""
    data = load_references(category)
    if data is None or not mask.any():
        return None
    return decide(type_scores(embed(rgb, mask), data["embeddings"], data["labels"]), data["floor"])


def detected_crop(path, category):
    """Run the real detector on one file; return its embedding, or None if no alarm / mask."""
    from inspection_api import inspect_image

    with Image.open(path) as image:
        result = inspect_image(image, category)
        rgb = np.array(image.convert("RGB").resize((256, 256)))
    mask = np.array(Image.open(BytesIO(base64.b64decode(result["mask_png_base64"])))) > 0
    if result["decision"] != "ANOMALY" or not mask.any():
        return None
    return embed(rgb, mask)


def build(category):
    root = category_path(category)
    folders = sorted(d for d in (root / "test").iterdir() if d.is_dir() and d.name != "good")
    if len(folders) < 2:
        raise SystemExit(f"{category}: at least two labelled defect folders are needed.")
    load_references.cache_clear()
    rng = np.random.default_rng(SEED)
    references, held_out = [], []
    for folder in folders:
        files = sorted(folder.glob("*.png"))
        free = [f for f in files if f"{folder.name}/{f.name}" not in DEMO]
        chosen = {free[i] for i in rng.permutation(len(free))[:len(files) // 2]}
        for f in files:
            (references if f in chosen else held_out).append((f, folder.name))

    vectors, labels = [], []
    for path, kind in references:
        vector = detected_crop(path, category)
        if vector is not None:
            vectors.append(vector)
            labels.append(kind)
    assert len(set(labels)) == len(folders), "a defect type has no detected reference image"
    bank = torch.stack(vectors)

    # Rejection floor from the references only (leave-one-out), never from held-out images.
    best = []
    for i in range(len(bank)):
        keep = [j for j in range(len(bank)) if j != i]
        best.append(type_scores(bank[i], bank[keep], [labels[j] for j in keep])[0][1])
    floor = float(np.quantile(best, .05))

    kinds = [f.name for f in folders]
    low_confidence = 0
    confusion = {k: {c: 0 for c in kinds + ["non_detecte"]} for k in kinds}
    for path, kind in held_out:
        vector = detected_crop(path, category)
        if vector is None:
            confusion[kind]["non_detecte"] += 1
        else:
            guess = decide(type_scores(vector, bank, labels), floor)
            confusion[kind][guess["type"]] += 1
            low_confidence += not guess["certain"]
    total = len(held_out)
    correct = sum(confusion[k][k] for k in kinds)
    missed = sum(confusion[k]["non_detecte"] for k in kinds)
    named = total - missed
    report = dict(category=category, seed=SEED, references=len(labels), held_out=total,
                  not_detected=missed, low_confidence=low_confidence, named=named, correct=correct,
                  accuracy_when_named=correct / named if named else None,
                  correct_over_all_held_out=correct / total, floor=floor,
                  confusion=confusion,
                  reference_files=[f"{k}/{p.name}" for p, k in references],
                  held_out_files=[f"{k}/{p.name}" for p, k in held_out])
    FOLDER.mkdir(parents=True, exist_ok=True)
    torch.save(dict(embeddings=bank, labels=labels, floor=floor), FOLDER / f"{category}.pt")
    (FOLDER / f"{category}_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    load_references.cache_clear()
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("_files")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="bottle", help="a category name, or: all")
    torch.set_num_threads(2)
    chosen = parser.parse_args().category
    if chosen != "all":
        build(chosen)
    else:
        for name in CATEGORIES:
            try:
                build(name)
            except (SystemExit, Exception) as error:  # no labelled types, data or checkpoint
                print(f"{name}: skipped ({getattr(error, 'detail', error)})")