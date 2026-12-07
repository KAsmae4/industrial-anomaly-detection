"""Diagnose why the app does not use the high-resolution detector.
Usage (from the project folder):  python check_part_detector.py visa_capsules
"""
import sys
import traceback

from PIL import Image

category = sys.argv[1] if len(sys.argv) > 1 else "visa_capsules"
print("1) importing visa_detector ...")
try:
    import visa_detector as v
    from benchmark import OUT, category_path
except Exception:
    traceback.print_exc()
    sys.exit("-> import failed: visa_detector.py is missing or not next to benchmark.py")
print("   OK, version with tiles:", hasattr(v, "tile_boxes"))
path = OUT / "checkpoints" / f"{category}_PartPatchCore.pt"
print("2) checkpoint:", path)
if not path.is_file():
    sys.exit(f"-> MISSING. Train it first:\n   python visa_detector.py --category {category} --evaluate")
print("   found,", round(path.stat().st_size / 2**20, 1), "MiB")
print("3) loading ...")
try:
    model, info = v.load_part_checkpoint(category)
    print("   threshold", round(info["threshold"], 4), "| bank patches", info["bank_patches"])
except Exception:
    traceback.print_exc()
    sys.exit("-> checkpoint could not be loaded")
files = [p for p in sorted((category_path(category) / "test").glob("*/*"))
         if p.parent.name != "good" and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")]
print("4) running on a defective test image:", files[0].name)
try:
    with Image.open(files[0]) as image:
        rgb, _ = v.load_rgb(image, category)
        print("   objects/tiles found:", len(v.part_boxes(v.clean(rgb, category)[0], category)))
        result = v.inspect_parts(image, category)
except Exception:
    traceback.print_exc()
    sys.exit("-> inference failed (error above)")
if result is None:
    sys.exit("-> returned None: no object/tile was found, so the app falls back to the old model")
print("   score", round(result["score"], 4), "threshold", round(result["threshold"], 4),
      "->", "ANOMALY" if result["score"] > result["threshold"] else "NORMAL")
print("DETECTOR OK. If the app still shows 'Carte du modèle', restart the server and "
      "make sure it runs the NEW inspection_api.py.")