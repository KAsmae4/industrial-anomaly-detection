"""Smoke-test the local inspection service and the multi-defect grid regression."""
import base64
from io import BytesIO
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import requests

MODES = ("auto", "focused", "wider", "crack")


def image_field(response, name):
    with Image.open(BytesIO(base64.b64decode(response[name], validate=True))) as image:
        assert image.size == (256, 256), (name, image.size)
        return np.array(image)


def inspect(client, base, category, content, mode, method="PatchCore", backend="pytorch"):
    response = client.post(f"{base}/inspect/{category}",
                           params={"coverage": mode, "method": method, "backend": backend},
                           files={"file": ("sample.png", content, "image/png")}, timeout=40)
    response.raise_for_status()
    result = response.json()
    assert result["category"] == category and result["contour_mode"] in MODES[1:]
    assert result["method"] == method and result["backend"] == backend
    assert np.isfinite([result["score"], result["threshold"]]).all()
    assert result["decision"] == ("ANOMALY" if result["score"] > result["threshold"] else "NORMAL")
    image_field(result, "overlay_png_base64")
    image_field(result, "outline_png_base64")
    mask = image_field(result, "mask_png_base64")
    assert set(np.unique(mask)) <= {0, 255}
    return result, mask > 0


def main(base):
    with requests.Session() as client:
        health = client.get(f"{base}/health", timeout=10)
        health.raise_for_status()
        categories = health.json()["categories"]
        assert set(categories) == {"bottle", "metal_nut", "carpet", "grid", "leather", "tile"}
        for category in categories:
            samples = {}
            for sample in ("normal", "defect"):
                response = client.get(f"{base}/sample/{category}/{sample}", timeout=10)
                response.raise_for_status()
                samples[sample] = response.content
            engines = [(method, "pytorch") for method in ("CAE", "PaDiM", "PatchCore")]
            if category == "bottle":
                engines.append(("PatchCore", "onnx"))
            for method, backend in engines:
                for sample, content in samples.items():
                    decisions = set()
                    for mode in MODES:
                        result, mask = inspect(client, base, category, content, mode, method, backend)
                        decisions.add((round(result["score"], 4), result["threshold"], result["decision"]))
                        if category == "grid" and sample == "normal" and method == "PatchCore":
                            assert result["decision"] == "NORMAL" and not result["review_required"] and not mask.any()
                    assert len(decisions) == 1, (category, sample, method, backend, decisions)
            print(f"{category}: {len(engines) * 8} inspections verified", flush=True)

        root = Path(__file__).resolve().parent / "data" / "grid"
        content = (root / "test" / "broken" / "009.png").read_bytes()
        result, mask = inspect(client, base, "grid", content, "auto")
        assert result["localization_method"] == "Grid pattern comparison"
        with Image.open(root / "ground_truth" / "broken" / "009_mask.png") as image:
            truth = np.array(image.convert("L").resize((256, 256), Image.Resampling.NEAREST)) > 0
        count, labels = cv2.connectedComponents(truth.astype(np.uint8))
        coverage = [float(mask[labels == i].mean()) for i in range(1, count)]
        assert len(coverage) == 3 and min(coverage) >= .90, coverage
        print("Grid broken/009.png coverage by annotated rupture:", [round(x, 3) for x in coverage])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8503")
