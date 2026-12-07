"""Download the six public MVTec AD categories with content validation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import urlopen

REPO = "foersben/mvtec-ad"
REV = "c75b39616f84db43677bcc8228caaafaf5096d7f"
CATEGORIES = ("bottle", "metal_nut", "carpet", "grid", "leather", "tile")
ROOT = Path(__file__).resolve().parent / "data"
PREFIX = "https://huggingface.co"


def read(url):
    for attempt in range(5):
        try:
            request_url = url
            if attempt and "/resolve/" in url:
                request_url += f"?download=true&retry={attempt}"
            with urlopen(request_url, timeout=22) as response:
                return response.read()
        except OSError:
            if attempt == 4:
                raise
            time.sleep(attempt + 1)


def files_for(category):
    url = f"{PREFIX}/api/datasets/{REPO}/tree/{REV}/{category}?recursive=true&limit=1000"
    entries = json.loads(read(url))
    return [item for item in entries if item["type"] == "file" and item["path"].endswith(".png")]


def fetch(item):
    key = item["path"]
    path = ROOT / key
    if path.is_file() and path.stat().st_size == item["size"]:
        return
    donor = ROOT.parent / ".mirror" / key
    if donor.is_file() and donor.stat().st_size == item["size"]:
        content = donor.read_bytes()
    else:
        content = read(f"{PREFIX}/datasets/{REPO}/resolve/{REV}/{quote(key)}")
    if len(content) != item["size"] or not content.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Invalid PNG: {key}")
    if item.get("lfs") and hashlib.sha256(content).hexdigest() != item["lfs"]["oid"]:
        raise ValueError(f"Checksum mismatch: {key}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    temporary.write_bytes(content)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("categories", nargs="*", default=CATEGORIES)
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    def fetch_category(category):
        entries = files_for(category)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i, _ in enumerate(pool.map(fetch, entries), 1):
                if i % 100 == 0 or i == len(entries):
                    print(category, i, "/", len(entries), flush=True)

    for category in args.categories:
        if category not in CATEGORIES:
            parser.error(f"unknown category {category}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch_category, args.categories))
    for filename in ("license.txt", "readme.txt"):
        (ROOT/filename).write_bytes(read(f"{PREFIX}/datasets/{REPO}/resolve/{REV}/{filename}"))
    (ROOT/"SOURCE.txt").write_text(f"MVTec AD (CC BY-NC-SA 4.0)\n"
                                 f"https://www.mvtec.com/research-teaching/datasets/mvtec-ad\n"
                                 f"{PREFIX}/datasets/{REPO}\nRevision {REV}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
