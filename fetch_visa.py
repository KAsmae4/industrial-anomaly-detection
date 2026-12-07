"""Download VisA and convert its 1-class split into MVTec AD folder layout."""
import csv
from pathlib import Path
import tarfile
from urllib.request import urlretrieve
from PIL import Image

VISA_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
VISA_CATEGORIES = (
    "candle", "capsules", "cashew", "chewinggum", "fryum",
    "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
)
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = ROOT / ".mirror" / "visa_raw"


def prepare_visa(categories=VISA_CATEGORIES):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tar_path = RAW_DIR / "VisA_20220922.tar"
    if not tar_path.is_file():
        print("Downloading VisA_20220922.tar (~1.9 GB)...")
        urlretrieve(VISA_URL, tar_path)

    split_file = RAW_DIR / "split_csv" / "1cls.csv"
    if not split_file.is_file():
        print("Extracting VisA archive...")
        with tarfile.open(tar_path) as tar:
            tar.extractall(RAW_DIR)

    with split_file.open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["object"] in categories]

    for row in rows:
        cat = f"visa_{row['object']}"
        split = row["split"]      # "train" or "test"
        label = "good" if row["label"] == "normal" else "anomaly"
        src_img = RAW_DIR / row["image"]
        stem = src_img.stem

        dst_img = DATA_DIR / cat / split / label / f"{stem}.png"
        if not dst_img.is_file():
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(src_img) as im:
                im.convert("RGB").save(dst_img, format="PNG")

        if split == "test" and label == "anomaly" and row["mask"]:
            src_mask = RAW_DIR / row["mask"]
            dst_mask = DATA_DIR / cat / "ground_truth" / "anomaly" / f"{stem}_mask.png"
            if not dst_mask.is_file():
                dst_mask.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(src_mask) as m:
                    # VisA masks store class IDs (1, 2...); binarize to 0/255
                    m.convert("L").point(lambda v: 255 if v > 0 else 0).save(dst_mask, format="PNG")

    print("VisA ready in data/visa_<category>/")


if __name__ == "__main__":
    prepare_visa()