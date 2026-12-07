"""Local FastAPI deployment of the measured project checkpoint."""
import base64
import csv
import hashlib
from contextlib import asynccontextmanager
from functools import lru_cache
from io import BytesIO
import subprocess
import sys
from threading import Lock

import numpy as np
import cv2
import onnxruntime as ort
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from matplotlib import colormaps
from PIL import Image, UnidentifiedImageError

from defect_type import predict as predict_defect_type
from visa_detector import inspect_parts
from benchmark import CATEGORIES, OUT, ROOT, SIZE, category_path, image_tensor, infer, make_model

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 24_000_000
TRAIN_LOCK = Lock()
training_process = None
TRAIN_LOG = OUT / "dashboard_training.log"


@lru_cache(maxsize=8)
def load_detector(category, method="PatchCore"):
    ratio = 0.1 if method == "PatchCore" else 0
    key = f"{category}_{method}_{ratio:g}"
    ckpt_path = OUT / "checkpoints" / f"{key}.pt"
    if not ckpt_path.is_file():
        alt_path = OUT / "checkpoints" / f"{category}_{method}.pt"
        if alt_path.is_file():
            ckpt_path = alt_path
        else:
            raise HTTPException(
                404,
                f"Checkpoint missing for {category} ({method}). Train it first via benchmark.py.",
            )
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = make_model(method, pretrained=False)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    threshold = float(checkpoint["threshold"])

    map_path = OUT / "maps" / f"{key}.npz"
    if map_path.is_file():
        with np.load(map_path) as maps:
            scale = float(maps["scale"])
    else:
        scale = threshold * 0.85

    if method in ("PaDiM", "CAE"):
        # The checkpoint threshold is calibrated using held-out normal training
        # images. Deployment must never retune it using test labels.
        scale = max(scale, threshold * 0.82)
    elif category.startswith("visa_"):
        scale = min(scale, threshold * 0.92)

    return model, threshold, scale


@asynccontextmanager
async def lifespan(_app):
    torch.set_num_threads(2)
    load_detector("bottle")
    yield


app = FastAPI(title="Project 15 | Visual Inspection", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "inspection.html")


@app.get("/results.csv", include_in_schema=False)
def results():
    return FileResponse(OUT / "results.csv", media_type="text/csv")


@app.get("/deployment.csv", include_in_schema=False)
def deployment_results():
    return FileResponse(OUT / "deployment" / "backend_latency.csv", media_type="text/csv")


@app.get("/figures/{name}", include_in_schema=False)
def benchmark_figure(name: str):
    if name not in ("coreset", "thresholds"):
        raise HTTPException(404, "Unknown figure.")
    return FileResponse(OUT / "figures" / f"{name}.png", media_type="image/png")


@app.get("/training")
def training_status():
    with TRAIN_LOCK:
        code = training_process.poll() if training_process is not None else None
        return {"status": "idle" if training_process is None else "running" if code is None
                else "finished" if code == 0 else "failed",
                "log": TRAIN_LOG.read_text(encoding="utf-8", errors="replace")[-3500:]
                if TRAIN_LOG.is_file() else ""}


@app.post("/train/{category}")
def train(category: str):
    """Run the shared category benchmark and resume from completed results."""
    global training_process
    if category not in CATEGORIES:
        raise HTTPException(404, "Unknown category.")
    with TRAIN_LOCK:
        if training_process is not None and training_process.poll() is None:
            raise HTTPException(409, "A training job is already running.")
        if (OUT / "parts" / f"{category}_results.csv").is_file():
            return {"status": "complete", "message": "This category already has measured results."}
        with TRAIN_LOG.open("w", encoding="utf-8") as log:
            training_process = subprocess.Popen(
                [sys.executable, "-u", "benchmark.py", "--categories", category],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        return {"status": "running", "message": "Training and evaluation started."}


def benchmark_sample(category, case):
    if category not in CATEGORIES or case not in ("normal", "defect"):
        raise HTTPException(404, "Unknown sample.")
    try:
        root = category_path(category)
    except FileNotFoundError as error:
        raise HTTPException(404, "Benchmark data unavailable.") from error
    files = sorted((root / "test").glob("*/*.png"))
    candidates = [file for file in files if (file.parent.name == "good") == (case == "normal")]
    if not candidates:
        raise HTTPException(404, "Benchmark sample unavailable.")
    path = candidates[0]
    if category.startswith("visa_"):
        pred_file = OUT / "predictions.csv"
        if pred_file.is_file():
            scores = {}
            want_label = 0 if case == "normal" else 1
            with pred_file.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    if (row["category"] == category and row["method"] == "PatchCore"
                            and float(row["ratio"]) == 0.1 and int(row["label"]) == want_label):
                        img_name = row["image"].replace("\\", "/").split("/")[-1]
                        scores[img_name] = float(row["score"])
            if scores:
                matched = [f for f in candidates if f.name in scores]
                if matched:
                    if case == "normal":
                        matched.sort(key=lambda f: scores[f.name])
                        path = matched[len(matched) // 2]
                    else:
                        path = max(matched, key=lambda f: scores[f.name])
    return root, path


@lru_cache(maxsize=8)
def dataset_test_images(category):
    root = category_path(category)
    return root, {
        hashlib.sha256(candidate.read_bytes()).digest(): candidate
        for candidate in (root / "test").glob("*/*.png")
    }


def uploaded_reference(category, filename, content):
    """Return the exact ground-truth mask only when the uploaded file is a dataset file."""
    try:
        root, images = dataset_test_images(category)
    except FileNotFoundError:
        return None, None
    digest = hashlib.sha256(content).digest()
    candidate = images.get(digest)
    if candidate is None:
        return None, None
    relative = candidate.relative_to(root).as_posix()
    if candidate.parent.name == "good":
        mask = Image.new("L", (256, 256))
    else:
        path = root / "ground_truth" / candidate.parent.name / f"{candidate.stem}_mask.png"
        if not path.is_file():
            return None, None
        with Image.open(path) as original:
            mask = original.convert("L").resize((256, 256), Image.Resampling.NEAREST)
            mask = mask.point(lambda value: 255 if value else 0)
    payload = BytesIO()
    mask.save(payload, format="PNG")
    return base64.b64encode(payload.getvalue()).decode("ascii"), relative


@app.get("/sample/{category}/{case}", include_in_schema=False)
def sample_image(category: str, case: str):
    if category not in CATEGORIES or case not in ("normal", "defect"):
        raise HTTPException(404, "Unknown sample.")
    sample = ROOT / "samples" / category / f"{case}.png"
    if not sample.is_file():
        _, sample = benchmark_sample(category, case)
    return FileResponse(sample, media_type="image/png")


@app.get("/sample/{category}/{case}/annotation", include_in_schema=False)
def sample_annotation(category: str, case: str):
    root, sample = benchmark_sample(category, case)
    packaged = ROOT / "samples" / category / f"{case}.png"
    if packaged.is_file() and packaged.read_bytes() != sample.read_bytes():
        raise HTTPException(404, "Annotation unavailable for the packaged sample.")
    size = (256, 256)
    mask = Image.new("L", size)
    if case == "defect":
        path = root / "ground_truth" / sample.parent.name / f"{sample.stem}_mask.png"
        if not path.is_file():
            raise HTTPException(404, "Annotation unavailable.")
        with Image.open(path) as original:
            mask = original.convert("L").resize(size, Image.Resampling.NEAREST)
            mask = mask.point(lambda value: 255 if value else 0)
    payload = BytesIO()
    mask.save(payload, format="PNG")
    return Response(payload.getvalue(), media_type="image/png")


@app.get("/health")
def health():
    return {"status": "ready", "categories": CATEGORIES}


@lru_cache(maxsize=1)
def onnx_detector():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(OUT / "deployment" / "bottle_patchcore_10.onnx"),
                                sess_options=options, providers=["CPUExecutionProvider"])


def metal_nut_hole(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    background = float(np.median(border))
    if background > 65 or np.quantile(gray, .85) - background < 25:
        return None
    cutoff = max(24, float(np.quantile(border, .95)) + 10)
    bright = (gray > cutoff).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - bright)
    center = labels[gray.shape[0] // 2, gray.shape[1] // 2]
    if not center:
        return None
    x, y, width, height, area = stats[center]
    touches_border = (x == 0 or y == 0 or x + width == gray.shape[1]
                      or y + height == gray.shape[0])
    if touches_border or not .01 < area / gray.size < .30:
        return None
    return labels == center


def bottle_rim(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    if np.median(border) < 200:
        return None
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    shapes, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not shapes:
        return None
    silhouette = np.zeros_like(gray)
    cv2.drawContours(silhouette, [max(shapes, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    row, col = (length // 2 for length in gray.shape)
    if not silhouette[row, col] or silhouette.mean() < .1:
        return None
    center_level = np.median(gray[row-8:row+9, col-8:col+9])
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        ((gray <= center_level + 8) & (silhouette > 0)).astype(np.uint8))
    center = labels[row, col]
    if center and .05 < stats[center, cv2.CC_STAT_AREA] / gray.size < .55:
        silhouette[labels == center] = 0
    return silhouette.astype(bool)


def focused_region(heat, foreground, scale, grow, wider=False):
    cutoff = max(scale, float(np.quantile(heat[foreground], .90 if wider else .95)))
    seeds = foreground & (heat > cutoff)
    if not grow or not seeds.any():
        return seeds, cutoff
    lower = max(scale, float(np.quantile(heat[foreground], .75 if wider else .85)))
    _, labels = cv2.connectedComponents((foreground & (heat > lower)).astype(np.uint8))
    return np.isin(labels, np.unique(labels[seeds])), lower


def grid_pattern_residual(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    signal = gray - cv2.GaussianBlur(gray, (0, 0), 9)
    spectrum = np.fft.fft2(signal)
    corr = np.fft.fftshift(np.fft.ifft2(abs(spectrum) ** 2).real)
    cy, cx = np.array(gray.shape) // 2
    if corr[cy, cx] <= 1e-8:
        return None
    corr /= corr[cy, cx]
    peaks = corr == cv2.dilate(corr, np.ones((5, 5), np.uint8))
    offsets = []
    for row, col in np.argwhere(peaks & (corr > .35)):
        dy, dx = row - cy, col - cx
        if (dy > 0 or (dy == 0 and dx > 0)) and 8 <= np.hypot(dy, dx) <= 65:
            offsets.append((float(corr[row, col]) - .004 * np.hypot(dy, dx), dy, dx))
    shifts = []
    for _, dy, dx in sorted(offsets, reverse=True):
        norm = np.hypot(dy, dx)
        if all(abs(dy * x - dx * y) > .22 * norm * np.hypot(y, x) for y, x in shifts):
            shifts.append((dy, dx))
        if len(shifts) == 3:
            break
    if len(shifts) < 2:
        return None
    neighbors = []
    for dy, dx in shifts:
        for sign in (-1, 1):
            y, x = dy * sign, dx * sign
            shifted = np.roll(signal, (y, x), axis=(0, 1))
            if y > 0:
                shifted[:y] = np.nan
            elif y < 0:
                shifted[y:] = np.nan
            if x > 0:
                shifted[:, :x] = np.nan
            elif x < 0:
                shifted[:, x:] = np.nan
            neighbors.append(shifted)
    comparison = np.stack(neighbors)
    valid = np.isfinite(comparison).sum(axis=0) >= 2
    residual = np.zeros_like(signal)
    residual[valid] = abs(signal[valid] - np.nanmedian(comparison[:, valid], axis=0))
    return cv2.GaussianBlur(residual, (0, 0), 2)


def grid_regions(residual, wider=False):
    center = float(np.median(residual))
    spread = max(float(np.median(np.abs(residual - center))) * 1.4826, 1e-5)
    peak = float(np.quantile(residual, .995))
    cutoff = max(center + (2.0 if wider else 2.9) * spread, (.27 if wider else .55) * peak)
    seeds = residual > max(center + (3.5 if wider else 4.5) * spread, (.50 if wider else .65) * peak)
    margin = max(1, round(.09 * min(residual.shape)))
    interior = np.zeros(residual.shape, dtype=bool)
    interior[margin:-margin, margin:-margin] = True
    seeds &= interior
    _, labels = cv2.connectedComponents((interior & (residual > cutoff)).astype(np.uint8))
    return np.isin(labels, np.unique(labels[seeds])), cutoff


def crack_regions(rgb, heat, foreground, automatic):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    ridges = np.zeros_like(gray)
    for sigma in (1., 1.7, 2.5):
        smooth = cv2.GaussianBlur(gray, (0, 0), sigma)
        xx = cv2.Sobel(smooth, -1, 2, 0)
        yy = cv2.Sobel(smooth, -1, 0, 2)
        xy = cv2.Sobel(smooth, -1, 1, 1)
        separation = np.sqrt((xx - yy)**2 + 4 * xy**2)
        major = (xx + yy + separation) / 2
        minor = (xx + yy - separation) / 2
        linearity = np.exp(-(np.abs(minor) / (.5 * (np.abs(major) + 1e-6)))**2)
        ridges = np.maximum(ridges, np.maximum(major, 0) * linearity * sigma**2)
    cutoff = float(np.quantile(ridges[foreground], .99 if automatic else .985))
    seeds = foreground & (ridges > cutoff) & (heat > np.quantile(heat[foreground], .50))
    if not seeds.any():
        return None
    candidates = (foreground & (ridges > cutoff * (.65 if automatic else .55))).astype(np.uint8)
    candidates = cv2.morphologyEx(candidates, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(candidates)
    accepted = []
    for label in np.unique(labels[seeds]):
        if label == 0:
            continue
        width, height, area = stats[label, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA]]
        span = max(width, height)
        if area >= 25 and span >= 25 and area / span <= 12:
            accepted.append(label)
    if not accepted:
        return None
    mask = np.isin(labels, accepted) & foreground
    weak = (foreground & (ridges > .45 * cutoff)).astype(np.uint8)
    weak = cv2.morphologyEx(weak, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, branches = cv2.connectedComponents(weak)
    extension = np.isin(branches, np.unique(branches[mask & (branches > 0)])) & foreground
    if mask.sum() < extension.sum() <= min(2 * mask.sum(), .08 * mask.size):
        mask |= extension
    return mask if mask.mean() <= .08 else None


def inspect_image(image, category, method="PatchCore", backend="pytorch", coverage="auto",
                  reference_mask=None, reference_source=None):
    from time import perf_counter

    if image.width * image.height > MAX_PIXELS:
        raise HTTPException(413, "Image exceeds the 24 megapixel limit.")
    part = inspect_parts(image, category) if method == "PatchCore" and backend == "pytorch" else None
    if part is None:
        model, threshold, scale = load_detector(category, method)
    leather_patchcore = category == "leather" and method == "PatchCore"
    if leather_patchcore:
        threshold *= 1.05
    tensor = image_tensor(image)[None]
    if part is not None:
        scores, maps, latency = np.array([part["score"]]), None, part["latency"]
        threshold, scale = part["threshold"], part["scale"]
    elif backend == "onnx":
        detector = onnx_detector()
        start = perf_counter()
        scores, maps = detector.run(None, {"image": tensor.numpy()})
        latency = (perf_counter() - start) * 1000
    else:
        scores, maps, times = infer(method, model, tensor)
        latency = float(times[0])
    score = float(np.asarray(scores).item())
    display_size = (256, 256)
    rgb = np.asarray(image.convert("RGB").resize(display_size), dtype=np.float32) / 255
    heat = part["heat"] if part is not None else np.asarray(
        Image.fromarray(maps.reshape(SIZE, SIZE)).resize(display_size, Image.Resampling.BILINEAR))
    outlined = np.round(rgb * 255).astype(np.uint8)
    foreground = np.ones(heat.shape, dtype=bool)
    if category == "metal_nut":
        hole = metal_nut_hole(outlined)
        if hole is not None:
            foreground = ~hole
    if category == "bottle":
        rim = bottle_rim(outlined)
        if rim is not None:
            foreground = rim
    if part is None and category.startswith("visa_"):
        hsv_bg = cv2.cvtColor(outlined, cv2.COLOR_RGB2HSV)
        if category == "visa_candle":
            gray_bg = cv2.cvtColor(outlined, cv2.COLOR_RGB2GRAY)
            _, fg_visa = cv2.threshold(gray_bg, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        else:
            fg_visa = ((hsv_bg[..., 1] > 55) & (hsv_bg[..., 2] > 40)).astype(np.uint8) * 255
        fg_visa = cv2.morphologyEx(fg_visa, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        if fg_visa.mean() > 10:
            foreground = fg_visa > 0

    grid_residual = grid_pattern_residual(outlined) if category == "grid" else None
    if grid_residual is None:
        region, cutoff = focused_region(heat, foreground, scale,
                                        grow=category == "bottle" or coverage == "wider",
                                        wider=coverage == "wider")
    else:
        region, cutoff = grid_regions(grid_residual, wider=coverage == 'wider')
    crack_region = None
    contour_mode = "wider" if coverage == "wider" else "focused"
    auto_crack = coverage == "auto" and category == "tile" and grid_residual is None
    if score > threshold and (coverage == "crack" or auto_crack):
        crack_domain = foreground
        if category == "metal_nut":
            gray = cv2.cvtColor(outlined, cv2.COLOR_RGB2GRAY)
            border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
            if np.median(border) <= 65:
                material = (gray > max(24, float(np.quantile(border, .95)) + 10)).astype(np.uint8)
                material = cv2.morphologyEx(material, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                shapes, _ = cv2.findContours(material, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if shapes:
                    silhouette = np.zeros_like(gray)
                    cv2.drawContours(silhouette, [max(shapes, key=cv2.contourArea)], -1, 1, cv2.FILLED)
                    interior = cv2.erode(silhouette, np.ones((15, 15), np.uint8))
                    if interior.mean() > .1:
                        crack_domain = foreground & (interior > 0)
        crack_region = crack_regions(outlined, heat, crack_domain, automatic=coverage == "auto")

    use_crack = crack_region is not None
    if use_crack and coverage == "auto" and category == "tile":
        blob_area = int(region.sum())
        crack_area = int(crack_region.sum())
        if blob_area > max(220, crack_area * 1.6):
            use_crack = False

    if use_crack:
        region = crack_region
        contour_mode = "crack"
    elif part is not None:
        region = part["region"]
        contour_mode = "focused"
    elif coverage == "auto" and grid_residual is None and score > threshold and category != "leather":
        expanded, expanded_cutoff = focused_region(heat, foreground, scale, grow=True, wider=True)
        if region.any() and region.sum() < expanded.sum() <= min(region.sum() * 2.5, .16 * region.size):
            region, cutoff = expanded, expanded_cutoff
            contour_mode = "wider"

    localization_notice = None
    if coverage == "crack" and crack_region is None:
        localization_notice = "crack_unconfirmed"
    elif category == "grid" and grid_residual is None:
        localization_notice = "grid_unconfirmed"
    visual_map = heat if grid_residual is None else grid_residual
    visual_floor = scale if grid_residual is None else cutoff
    top = 2 * threshold if part is not None else max(visual_floor, float(visual_map.max()), 1e-12)
    colors = colormaps["turbo"](np.clip(visual_map / top, 0, 1))[..., :3]
    overlay = np.round((.45 * rgb + .55 * colors) * 255).astype(np.uint8)
    mask = region.astype(np.uint8) * 255
    if score <= threshold and grid_residual is None:
        mask.fill(0)
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 8
    if category == "bottle" and score <= threshold:
        min_area = .0025 * mask.size
    regions = [contour for contour in contours if cv2.contourArea(contour) >= min_area]
    retained = np.zeros_like(mask)
    cv2.drawContours(retained, regions, -1, 255, cv2.FILLED)
    mask &= retained
    defect = None
    zone = mask > 0
    if not zone.any():  # no contour: describe the most unusual 2 % of the object instead
        zone = foreground & (heat >= np.quantile(heat[foreground], .98))
    defect = predict_defect_type(category, np.round(rgb * 255).astype(np.uint8), zone)
    cv2.drawContours(outlined, regions, -1, (255, 75, 105), 2)

    def encode_png(pixels):
        png = BytesIO()
        Image.fromarray(pixels).save(png, format="PNG")
        return base64.b64encode(png.getvalue()).decode("ascii")
    result = {
        "category": category,
        "method": method,
        "backend": backend,
        "coreset_ratio": .10 if method == "PatchCore" else None,
        "decision": "ANOMALY" if score > threshold else "NORMAL",
        "review_required": bool(score <= threshold and grid_residual is not None and mask.any()),
        "defect_type": defect,
        "score": score,
        "threshold": threshold,
        "model_inference_ms": latency,
        "local_threshold": cutoff,
        "contour_mode": contour_mode,
        "localization_notice": localization_notice,
        "localization_method": "Crack refinement" if use_crack
        else "Object-level PatchCore" if part is not None
        else "Grid pattern comparison" if grid_residual is not None else "Model heatmap",
        "overlay_png_base64": encode_png(overlay),
        "mask_png_base64": encode_png(mask),
        "outline_png_base64": encode_png(outlined),
    }
    if reference_mask is not None:
        result["reference_annotation_png_base64"] = reference_mask
        result["reference_source"] = reference_source
    return result


@app.get("/demo/{case}")
def demo(case: str):
    """Run the included normal or defect bottle and display its heatmap."""
    folders = {"normal": "good", "defect": "broken_large"}
    if case not in folders:
        raise HTTPException(404, "Choose normal or defect.")
    sample = ROOT / "samples" / "bottle" / f"{case}.png"
    if not sample.is_file():
        sample = category_path("bottle") / "test" / folders[case] / "000.png"
    with Image.open(sample) as image:
        result = inspect_image(image, "bottle")
    return HTMLResponse(
        f'<h1>Project 15 | Bottle inspection</h1><p>PatchCore (10%)</p>'
        f'<h2>{result["decision"]}</h2>'
        f'<h3>{"Aucun défaut détecté" if result["decision"] != "ANOMALY" else "Type probable : " + result["defect_type"]["label"] if result["defect_type"] else "Type non disponible"}</h3>'
        f'<p>Score {result["score"]:.4f} '
        f'&nbsp; Threshold {result["threshold"]:.4f}</p>'
        f'<img alt="Anomaly heatmap overlay" src="data:image/png;base64,{result["overlay_png_base64"]}">'
        '<p><a href="/demo/normal">Normal bottle</a> · '
        '<a href="/demo/defect">Defective bottle</a> · <a href="/docs">Upload via API</a></p>'
    )


@app.post("/inspect/{category}")
def inspect(category: str, file: UploadFile = File(...), method: str = "PatchCore",
            backend: str = "pytorch", coverage: str = "auto"):
    """Upload a PNG, JPEG, BMP or TIFF image for one of the benchmarked categories."""
    if category not in CATEGORIES:
        raise HTTPException(404, "Unknown dataset category.")
    if method not in ("CAE", "PaDiM", "PatchCore"):
        raise HTTPException(400, "Unknown detection method.")
    if coverage not in ("auto", "focused", "wider", "crack"):
        raise HTTPException(400, "Unknown contour mode.")
    if backend not in ("pytorch", "onnx") or (
        backend == "onnx" and (category, method) != ("bottle", "PatchCore")
    ):
        raise HTTPException(400, "ONNX is available for bottle PatchCore.")
    content = file.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "File exceeds the 10 MiB limit.")
    reference_mask, reference_source = uploaded_reference(category, file.filename, content)
    try:
        with Image.open(BytesIO(content), formats=("PNG", "JPEG", "BMP", "TIFF")) as image:
            return inspect_image(image, category, method, backend, coverage,
                                 reference_mask, reference_source)
    except Image.DecompressionBombError as error:
        raise HTTPException(413, "Image is too large.") from error
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(400, "Upload a readable PNG, JPEG, BMP or TIFF.") from error