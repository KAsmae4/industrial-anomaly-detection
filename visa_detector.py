"""Object-level PatchCore for multi-object VisA trays (candles, capsules, ...).

Why: on a tray the global 64x64 image is too coarse for small defects, and the
objects cast shadows on each other. This detector
  1. finds each object in the tray (candles) or cuts the tray into overlapping
     tiles (capsules: ~20 small, touching objects),
  2. crops it from the full-resolution image (square, 96x96),
  3. runs a PatchCore trained ONLY on normal crops (train/good),
  4. fixes the threshold on held-out NORMAL calibration images (never on test).
The image score is the maximum crop score. No score is ever modified by hand.

Train:     python visa_detector.py --category visa_candle
Evaluate:  python visa_detector.py --category visa_candle --evaluate
"""
import argparse
import csv
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from benchmark import MEAN, OUT, SEED, category_path, make_model
from anomalib.models.components import KCenterGreedy

WORK = 512        # working resolution of the whole tray
# tile mode: working size, and how tiles are chosen ("objects" = only tiles with coloured
# objects, "all" = whole surface, for textures where thin cracks need full resolution)
TILE_CATEGORIES = {"visa_capsules": (768, "objects"), "tile": (768, "all")}
DEFAULT_TILE = 192
TILING = {c: {"work": w, "tile": DEFAULT_TILE} for c, (w, _) in TILE_CATEGORIES.items()}


def configure(category, tile=None, work=None):
    """Tile size (in working pixels) per category; stored in the checkpoint."""
    if category in TILING:
        TILING[category]["tile"] = int(tile or TILING[category]["tile"])
        TILING[category]["work"] = int(work or TILING[category]["work"])
MAX_BANK = 60000  # random cap before the coreset (keeps training fast)
CROP = 96         # canonical size of one object crop
CORESET = .10
EXTS = ("*.png", "*.jpg", "*.jpeg", "*.JPG", "*.bmp")


def _std():
    from benchmark import STD
    return STD


def tile_boxes(rgb, mode, tile):
    """Overlapping square tiles that contain objects (coloured pixels on a grey tray)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    colored = ((hsv[..., 1] > 55) & (hsv[..., 2] > 40)).astype(np.uint8)
    colored = cv2.morphologyEx(colored, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    outlines, _ = cv2.findContours(colored, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(colored)
    cv2.drawContours(filled, outlines, -1, 1, cv2.FILLED)
    fg = cv2.dilate(filled, np.ones((15, 15), np.uint8)) > 0
    if mode == "all":
        fg = np.ones(fg.shape, bool)
    size = rgb.shape[0]
    stride = round(tile * 2 / 3)
    boxes = []
    starts = list(range(0, size - tile + 1, stride))
    if starts[-1] != size - tile:          # the last tile must reach the image border
        starts.append(size - tile)
    for y in starts:
        for x in starts:
            if fg[y:y + tile, x:x + tile].mean() < .02:
                continue
            mask = np.zeros(fg.shape, bool)
            mask[y:y + tile, x:x + tile] = fg[y:y + tile, x:x + tile]
            boxes.append((mask, x, y, tile, tile, 1.0))
    return boxes


def part_boxes(rgb, category):
    """Return [(mask, x, y, w, h, crop_factor)] for every object / tile."""
    if category in TILE_CATEGORIES:
        return tile_boxes(rgb, TILE_CATEGORIES[category][1], TILING[category]["tile"])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if category == "visa_candle":              # wax is much brighter than the tray
        _, fg = cv2.threshold(cv2.GaussianBlur(gray, (0, 0), 2), 0, 255,
                              cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    else:                                       # distance to the border colour
        lab = cv2.cvtColor(cv2.bilateralFilter(rgb, 5, 35, 35), cv2.COLOR_RGB2LAB).astype(np.float32)
        border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        med = np.median(border, 0)
        mad = np.maximum(np.median(np.abs(border - med), 0) * 1.4826, 4.0)
        fg = (np.linalg.norm((lab - med) / mad, axis=2) > 3.2).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    parts = []
    for k in range(1, count):
        x, y, w, h, area = stats[k]
        if area < .006 * rgb.shape[0] * rgb.shape[1] or x <= 1 or y <= 1 \
                or x + w >= rgb.shape[1] - 1 or y + h >= rgb.shape[0] - 1:
            continue
        parts.append(((labels == k), x, y, w, h, 1.3))
    rows = rgb.shape[0] / 4
    return sorted(parts, key=lambda p: (round(p[2] / rows), p[1]))


def crop_part(rgb, box):
    """Square crop (side = factor x object size) resized to CROP x CROP."""
    _, x, y, w, h, factor = box
    side = factor * max(w, h)
    cx, cy = x + w / 2, y + h / 2
    scale = CROP / side
    matrix = np.array([[scale, 0, CROP / 2 - scale * cx],
                       [0, scale, CROP / 2 - scale * cy]], np.float32)
    crop = cv2.warpAffine(rgb, matrix, (CROP, CROP), flags=cv2.INTER_AREA,
                          borderMode=cv2.BORDER_REPLICATE)
    return torch.from_numpy(crop).permute(2, 0, 1).float().div_(255), matrix


GLARE_FIX = True   # set False only to compare


def load_rgb(source, category=None):
    """Return (rgb, frame). frame = (y0, y1, x0, x1) of the kept area as fractions of
    the original image (black scanner bands are cut for capsules)."""
    image = source if isinstance(source, Image.Image) else Image.open(source)
    with image:
        rgb = image.convert("RGB")
        frame = (0., 1., 0., 1.)
        if category == "visa_capsules":
            small = np.asarray(rgb.resize((256, 256))).mean(2)
            rows, cols = np.where(small.mean(1) > 35)[0], np.where(small.mean(0) > 35)[0]
            if len(rows) > 64 and len(cols) > 64:
                frame = (rows[0] / 256, (rows[-1] + 1) / 256, cols[0] / 256, (cols[-1] + 1) / 256)
                w, h = rgb.size
                rgb = rgb.crop((round(frame[2] * w), round(frame[0] * h),
                                round(frame[3] * w), round(frame[1] * h)))
        size = TILING[category]["work"] if category in TILING else WORK
        return np.asarray(rgb.resize((size, size), Image.Resampling.LANCZOS)), frame


def glare_mask(rgb, category):
    """Specular reflections ON the glossy objects: almost white pixels that lie inside the
    outline of a coloured object. Bright tray background is never touched."""
    if category != "visa_capsules" or not GLARE_FIX:
        return np.zeros(rgb.shape[:2], bool)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    colored = ((hsv[..., 1] > 70) & (hsv[..., 2] > 40)).astype(np.uint8)
    colored = cv2.morphologyEx(colored, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    outlines, _ = cv2.findContours(colored, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    inside = np.zeros(colored.shape, np.uint8)
    cv2.drawContours(inside, outlines, -1, 1, cv2.FILLED)      # fills the holes made by glare
    white = ((hsv[..., 1] < 55) & (hsv[..., 2] > 210)).astype(np.uint8)
    return cv2.dilate(white & inside, np.ones((5, 5), np.uint8)) > 0


def clean(rgb, category):
    """Remove reflections by inpainting BEFORE segmentation, training and scoring,
    so the model never sees them (same step for train, calibration and test)."""
    glare = glare_mask(rgb, category)
    if glare.any():
        rgb = cv2.inpaint(rgb, glare.astype(np.uint8) * 255, 4, cv2.INPAINT_TELEA)
    return rgb, glare


@torch.inference_mode()
def run_parts(model, rgb, category, view=False, batch=16):
    """Score every object/tile of one tray (crops go through the model in batches).
    Returns heat (used for scores, thresholds and contours) and the parts; with
    view=True also a display-only map that covers whole tiles (no mask edges)."""
    heat = np.zeros(rgb.shape[:2], np.float32)
    shown = np.zeros(rgb.shape[:2], np.float32)
    parts = []
    model.eval()
    boxes = part_boxes(rgb, category)
    crops = [crop_part(rgb, box) for box in boxes]
    for start in range(0, len(boxes), batch):
        chunk = crops[start:start + batch]
        x = torch.stack([(crop - MEAN[0]) / _std()[0] for crop, _ in chunk])
        output = model(x)
        maps = output.anomaly_map.reshape(len(chunk), CROP, CROP).numpy().astype(np.float32)
        scores = output.pred_score.reshape(-1).numpy()
        for box, (_, matrix), crop_map, score in zip(boxes[start:start + batch], chunk, maps, scores):
            back = cv2.warpAffine(crop_map, matrix, rgb.shape[1::-1],
                                  flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            inside = box[0]
            heat[inside] = np.maximum(heat[inside], back[inside])
            if view:
                _, x0, y0, w, h, _ = box
                shown[y0:y0 + h, x0:x0 + w] = np.maximum(shown[y0:y0 + h, x0:x0 + w],
                                                         back[y0:y0 + h, x0:x0 + w])
            parts.append(dict(score=float(score), mask=inside, box=box[1:5]))
    return (heat, parts, shown) if view else (heat, parts)


def _files(folder):
    found = []
    for pattern in EXTS:
        found.extend(folder.glob(pattern))
    return sorted(set(found))


def split_files(category):
    """Same split as benchmark.py: 1/5 of the normal images = calibration (normal only)."""
    directory = category_path(category)
    files = _files(directory / "train" / "good")
    assert len(files) >= 20, f"{directory}: not enough normal images"
    order = np.random.default_rng(SEED).permutation(len(files))
    ncal = (len(files) + 4) // 5
    return directory, [files[i] for i in order[:ncal]][:150], [files[i] for i in order[ncal:]]


def calibration(model, cal, category):
    """Scores of NORMAL calibration images: image score, per-image peak, all pixel values."""
    scores, peaks, pixels = [], [], []
    for path in cal:
        heat, parts = run_parts(model, clean(load_rgb(path, category)[0], category)[0], category)
        if parts:
            inside = np.any([p["mask"] for p in parts], axis=0)
            scores.append(max(p["score"] for p in parts))
            peaks.append(float(heat[inside].max()))
            pixels.append(heat[inside])
    return np.array(scores), np.array(peaks), np.concatenate(pixels)


def with_threshold(info, scores, peaks, pixels, quantile):
    info = dict(info)
    info.update(threshold=float(np.quantile(scores, quantile, method="higher")),
                pixel_cutoff=float(np.quantile(peaks, quantile, method="higher")),
                scale=float(np.quantile(pixels, .995)), calibration_quantile=quantile,
                calibration_images=len(scores))
    return info


def variant(category, tile):
    """File suffix: the default tile size keeps the name the app loads."""
    return f"_tile{tile}" if tile and category in TILING and tile != DEFAULT_TILE else ""


def save_checkpoint(info, category, suffix=""):
    (OUT / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.save(info, OUT / "checkpoints" / f"{category}_PartPatchCore{suffix}.pt")


def fit(category, max_train=120, random_weights=False, quantile=.99, tile=None):
    torch.manual_seed(SEED)
    configure(category, tile)
    _, cal, rest = split_files(category)
    train = rest[:max_train]
    crops = []
    for path in train:
        rgb = clean(load_rgb(path, category)[0], category)[0]
        crops += [crop_part(rgb, box)[0] for box in part_boxes(rgb, category)]
    assert crops, "no object found in the training images"
    images = torch.stack(crops)
    model = make_model("PatchCore", pretrained=not random_weights)
    model.train()
    with torch.no_grad():
        for batch in images.split(16):
            model((batch - MEAN) / _std())
    bank = model.memory_bank
    if len(bank) > MAX_BANK:
        bank = bank[torch.randperm(len(bank))[:MAX_BANK]]
    keep = KCenterGreedy(bank, CORESET).select_coreset_idxs()
    model.memory_bank = bank[keep]
    model.eval()
    base = dict(state=model.state_dict(), method="PartPatchCore", category=category, seed=SEED,
                train_crops=len(crops), bank_patches=len(model.memory_bank),
                tile=TILING.get(category, {}).get("tile", 0), work=TILING.get(category, {}).get("work", WORK))
    cal_scores, peaks, pixels = calibration(model, cal, category)
    info = with_threshold(base, cal_scores, peaks, pixels, quantile)
    save_checkpoint(info, category, variant(category, tile))
    print(f"{category}: {len(crops)} crops, bank {len(model.memory_bank)}, threshold "
          f"{info['threshold']:.4f} (quantile {quantile} of {len(cal_scores)} normal images)", flush=True)
    return model, info, (cal_scores, peaks, pixels)


def recalibrate(category, quantile, tile=None):
    """Change only the threshold (fast, no retraining), from NORMAL calibration images."""
    load_part_checkpoint.cache_clear()
    suffix = variant(category, tile)
    model, info = load_part_checkpoint(category, suffix)
    assert model is not None, "train first: python visa_detector.py --category " + category
    _, cal, _ = split_files(category)
    stats = calibration(model, cal, category)
    info = with_threshold(info, *stats, quantile)
    save_checkpoint(info, category, suffix)
    print(f"{category}: threshold {info['threshold']:.4f} (quantile {quantile} "
          f"of {len(stats[0])} normal images)", flush=True)
    return model, info, stats


def _append(path, rows):
    new = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)


def evaluate(category, model, info, stats):
    """Test-set metrics. The threshold ALWAYS comes from normal calibration images;
    several quantiles are reported to show the false-positive / recall trade-off."""
    directory = category_path(category)
    labels, scores = [], []
    for path in sorted((directory / "test").glob("*/*")):
        if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
            continue
        _, parts = run_parts(model, clean(load_rgb(path, category)[0], category)[0], category)
        if parts:
            labels.append(path.parent.name != "good")
            scores.append(max(p["score"] for p in parts))
    labels, scores = np.array(labels), np.array(scores)
    auroc = roc_auc_score(labels, scores)

    def row(quantile, threshold):
        pred = scores > threshold
        tp, fp = int((pred & labels).sum()), int((pred & ~labels).sum())
        tn, fn = int((~pred & ~labels).sum()), int((~pred & labels).sum())
        return dict(method="PartPatchCore", category=category, tile=info.get("tile", 0), quantile=quantile,
                    threshold=threshold, auroc_img=auroc, tp=tp, fp=fp, tn=tn, fn=fn,
                    f1=2 * tp / max(1, 2 * tp + fp + fn), recall=tp / max(1, tp + fn),
                    fpr=fp / max(1, fp + tn), bank_patches=info["bank_patches"], seed=SEED)

    rows = [row(q, float(np.quantile(stats[0], q, method="higher"))) for q in (.90, .95, .99, 1.0)]
    _append(OUT / "part_patchcore_thresholds.csv", rows)
    chosen = row(info.get("calibration_quantile"), info["threshold"])
    _append(OUT / "part_patchcore_results.csv", [chosen])
    for r in rows + [chosen]:
        tag = "USED" if r is chosen else f"q={r['quantile']}"
        print(f"  {tag:>7}  thr {r['threshold']:.3f}  F1 {r['f1']:.3f}  recall {r['recall']:.3f}  "
              f"FPR {r['fpr']:.3f}  (tp {r['tp']} fp {r['fp']} tn {r['tn']} fn {r['fn']})")
    print(f"  image AUROC {auroc:.4f}", flush=True)


@lru_cache(maxsize=2)
def load_part_checkpoint(category, suffix=""):
    path = OUT / "checkpoints" / f"{category}_PartPatchCore{suffix}.pt"
    if not path.is_file():
        return None, None
    info = torch.load(path, map_location="cpu", weights_only=True)
    configure(category, info.get("tile"), info.get("work"))     # same tiling as in training
    model = make_model("PatchCore", pretrained=False)
    model.load_state_dict(info["state"])
    model.eval()
    return model, info


def inspect_parts(image, category):
    """Used by the web app. Returns None when no part detector is available."""
    model, info = load_part_checkpoint(category)
    if model is None:
        return None
    raw, frame = load_rgb(image, category)
    rgb, glare = clean(raw, category)
    start = time.perf_counter()
    heat, parts, shown = run_parts(model, rgb, category, view=True)
    latency = 1000 * (time.perf_counter() - start)
    if not parts:
        return None
    score = max(p["score"] for p in parts)
    region = np.zeros(heat.shape, bool)
    cutoff = info["pixel_cutoff"] * (0.72 if category == "visa_capsules" else 1.0)
    for part in parts:
        if part["score"] > info["threshold"]:
            hot = part["mask"] & ~glare & (heat > cutoff)
            if not hot.any():                      # blurred maps: keep the hottest zone
                hot = part["mask"] & ~glare & (heat > .75 * heat[part["mask"]].max())
            region |= hot
    # noise removal: smooth map for display, clean contour (no specks, no pin-holes)
    sigma = .012 * heat.shape[0]
    shown = cv2.GaussianBlur(shown, (0, 0), sigma)
    region = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(region)
    keep = [k for k in range(1, count) if stats[k, cv2.CC_STAT_AREA] >= .0004 * region.size]
    region = np.isin(labels, keep)
    heat = shown
    y0, y1, x0, x1 = (round(v * 256) for v in (frame[0], frame[1], frame[2], frame[3]))
    full_heat, full_region = np.zeros((256, 256), np.float32), np.zeros((256, 256), bool)
    full_heat[y0:y1, x0:x1] = cv2.resize(heat, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    full_region[y0:y1, x0:x1] = cv2.resize(region.astype(np.uint8), (x1 - x0, y1 - y0),
                                           interpolation=cv2.INTER_NEAREST) > 0
    return dict(score=score, threshold=info["threshold"], scale=info["scale"],
                heat=full_heat, region=full_region,
                latency=latency, parts=len(parts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", required=True)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--recalibrate", action="store_true",
                        help="keep the trained model, only recompute the threshold (fast)")
    parser.add_argument("--max-train", type=int, default=120)
    parser.add_argument("--quantile", type=float, default=.99,
                        help="quantile of NORMAL calibration scores used as threshold")
    parser.add_argument("--tile", type=int, default=None,
                        help="tile size in working pixels (default 192). Smaller = finer detail. "
                             "A non-default value is saved beside the main checkpoint, not over it")
    parser.add_argument("--activate-tile", type=int, default=None,
                        help="copy the checkpoint trained with --tile N to the one the app loads")
    parser.add_argument("--random-weights", action="store_true", help="smoke test only")
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    if args.activate_tile:
        import shutil
        folder = OUT / "checkpoints"
        shutil.copy(folder / f"{args.category}_PartPatchCore_tile{args.activate_tile}.pt",
                    folder / f"{args.category}_PartPatchCore.pt")
        raise SystemExit(f"{args.category}: the app now uses tile {args.activate_tile}. Restart it.")
    if args.recalibrate:
        trained = recalibrate(args.category, args.quantile, args.tile)
    else:
        trained = fit(args.category, args.max_train, args.random_weights, args.quantile, args.tile)
    if args.evaluate:
        evaluate(args.category, *trained)