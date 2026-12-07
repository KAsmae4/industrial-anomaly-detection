"""Recompute score, IoU and coverage for the three bottle cases of Table 8 with the real app code.
Run from the project folder:  python check_cases.py"""
import base64
from io import BytesIO

import numpy as np
from PIL import Image

from benchmark import category_path
from inspection_api import inspect_image

CASES = ["contamination/004", "good/006", "good/000"]
root = category_path("bottle")


def fr(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


for case in CASES:
    kind, name = case.split("/")
    with Image.open(root / "test" / kind / f"{name}.png") as image:
        result = inspect_image(image, "bottle", "PatchCore", "pytorch", "auto")
    predicted = np.array(Image.open(BytesIO(base64.b64decode(result["mask_png_base64"])))) > 0
    if kind == "good":
        truth = np.zeros((256, 256), bool)
    else:
        with Image.open(root / "ground_truth" / kind / f"{name}_mask.png") as mask:
            truth = np.array(mask.convert("L").resize((256, 256), Image.Resampling.NEAREST)) > 0
    inter, union, target = (predicted & truth).sum(), (predicted | truth).sum(), truth.sum()
    iou = f"{fr(100 * inter / union, 1)} %" if target and union else "non défini"
    cov = f"{fr(100 * inter / target, 1)} %" if target else "non défini (|G| = 0)"
    print(f"{case:18} {result['decision']:8} score {fr(result['score'], 3)} / seuil {fr(result['threshold'], 3)}"
          f"  | pixels prédits {int(predicted.sum()):5d}  | IoU {iou}  | couverture {cov}")
