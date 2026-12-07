"""Normal-only MVTec AD experiments using Anomalib and a custom PyTorch CAE."""
import argparse
import csv
import gc
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn
from torch.nn import functional as F
from anomalib.models.image.padim.torch_model import PadimModel
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from anomalib.models.components import KCenterGreedy

# 64 = original run. Set P15_SIZE=128 to train separately in output_128.
SIZE = int(os.environ.get("P15_SIZE", "64"))
assert SIZE in (64, 128), "P15_SIZE must be 64 or 128"
PIXELS = 256
SEED = 42

MVTEC_CATEGORIES = (
    "bottle", "carpet", "grid", "leather", "metal_nut", "tile",
)
VISA_CATEGORIES = (
    "visa_candle", "visa_capsules",
)
CATEGORIES = MVTEC_CATEGORIES + VISA_CATEGORIES

ROOT = Path(__file__).resolve().parent
OUT = ROOT / ("output" if SIZE == 64 else f"output_{SIZE}")
MEAN = torch.tensor([.485, .456, .406])[None, :, None, None]
STD = torch.tensor([.229, .224, .225])[None, :, None, None]


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Conv2d(3, 16, 4, 2, 1), nn.ReLU(),
                                    nn.Conv2d(16, 32, 4, 2, 1), nn.ReLU(),
                                    nn.Conv2d(32, 8, 4, 2, 1))
        self.decode = nn.Sequential(nn.ConvTranspose2d(8, 32, 4, 2, 1), nn.ReLU(),
                                    nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
                                    nn.ConvTranspose2d(16, 3, 4, 2, 1), nn.Sigmoid())

    def forward(self, x):
        return self.decode(self.encode(x))


def make_model(method, pretrained=True):
    if method == "CAE":
        return Autoencoder()
    local = ROOT / "resnet18.a1_in1k.safetensors"
    use_local = pretrained and local.is_file()
    if method == "PaDiM":
        model = PadimModel(backbone="resnet18", layers=["layer1", "layer2", "layer3"],
                           pre_trained=pretrained and not use_local, n_features=32)
    else:
        model = PatchcoreModel(backbone="resnet18", layers=["layer2", "layer3"],
                               pre_trained=pretrained and not use_local, num_neighbors=1)
    if use_local:
        from safetensors.torch import load_file

        extractor = model.feature_extractor.feature_extractor
        weights = load_file(str(local))
        extractor.load_state_dict({
            key: weights.get(key, tensor) if key.endswith("num_batches_tracked") else weights[key]
            for key, tensor in extractor.state_dict().items()
        })
    return model


def load_image(path, size=SIZE):
    with Image.open(path) as image:
        return image_tensor(image, size)


def image_tensor(image, size=SIZE):
    rgb = np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS))
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255)


def fit_model(method, model, images):
    if method == "CAE":
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        for _ in range(18):
            for indices in torch.randperm(len(images)).split(16):
                x = images[indices]
                optimizer.zero_grad()
                F.mse_loss(model(x), x).backward()
                optimizer.step()
        return
    model.train()
    with torch.no_grad():
        for x in images.split(16):
            model((x - MEAN) / STD)
        if method == "PaDiM":
            model.fit()


@torch.inference_mode()
def infer(method, model, images):
    scores, maps, latency = [], [], []
    model.eval()
    for x in images.split(1):
        start = time.perf_counter()
        if method == "CAE":
            heat = (x - model(x)).square().mean(1, keepdim=True)
            score = heat.flatten(1).topk(round(.01 * SIZE * SIZE)).values.mean(1)
        else:
            output = model((x - MEAN) / STD)
            heat, score = output.anomaly_map, output.pred_score
        latency.append(1000 * (time.perf_counter() - start))
        maps.append(heat.reshape(SIZE, SIZE).numpy())
        scores.append(float(score))
    return np.asarray(scores), np.stack(maps), np.asarray(latency)


def pixel_metrics(masks, maps):
    # All methods use the same evaluation raster, with 8-connected regions.
    scores = np.stack([cv2.resize(m, (PIXELS, PIXELS)) for m in maps])
    labels = masks.ravel()
    weights = np.ones(masks.shape, dtype=np.float32)
    for mask, weight in zip(masks, weights):
        count, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"), connectivity=8)
        if count > 1:
            factor = np.ones(count)
            factor[1:] = 1 / stats[1:, cv2.CC_STAT_AREA]
            weight[:] = factor[components]
    fpr, pro, _ = roc_curve(labels, scores.ravel(), sample_weight=weights.ravel(),
                             drop_intermediate=False)
    stop = np.searchsorted(fpr, .30, side="right")
    integral = np.trapezoid(np.r_[pro[:stop], np.interp(.30, fpr, pro)], np.r_[fpr[:stop], .30])
    return roc_auc_score(labels, scores.ravel()), integral / .30


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def evaluate(category, method, ratio, model, cal, test, labels, masks, files, types):
    key = f"{category}_{method}_{ratio:g}"
    cal_scores, cal_maps, _ = infer(method, model, cal)
    infer(method, model, test[:1])
    rss = psutil.Process().memory_info().rss / 2**20
    scores, maps, elapsed = infer(method, model, test)
    auroc_pix, pro = pixel_metrics(masks, maps)
    threshold_rows = []
    for q in (.90, .95, .99):
        threshold = np.quantile(cal_scores, q, method="higher")
        pred = scores > threshold
        tp, fp, tn, fn = (int(a.sum()) for a in (pred & labels, pred & ~labels,
                                               ~pred & ~labels, ~pred & labels))
        threshold_rows.append(dict(method=method, category=category, ratio=ratio, quantile=q,
                                   threshold=threshold, tp=tp, fp=fp, tn=tn, fn=fn,
                                   f1=2*tp/max(1,2*tp+fp+fn), recall=tp/(tp+fn), fpr=fp/(fp+tn)))
    primary = threshold_rows[-1]
    checkpoint = OUT / "checkpoints" / (key + ".pt")
    torch.save(dict(state=model.state_dict(), method=method, threshold=float(primary["threshold"]),
                    seed=SEED, category=category), checkpoint)
    np.savez_compressed(OUT / "maps" / (key + ".npz"), heat=maps,
                        scale=np.quantile(cal_maps, .995), scores=scores)
    predictions = [dict(method=method, category=category, ratio=ratio, image=path.name,
                        defect_type=kind, label=int(label), score=score,
                        alarm=int(score>primary["threshold"]))
                   for path, kind, label, score in zip(files, types, labels, scores)]
    bank = model.memory_bank if method == "PatchCore" else torch.empty(0)
    row = {**primary, "seed": SEED, "auroc_img": roc_auc_score(labels,scores),
           "auroc_pix": auroc_pix, "pro": pro, "time_ms": np.median(elapsed),
           "model_mib": checkpoint.stat().st_size/2**20, "process_rss_mib": rss,
           "bank_patches":len(bank), "bank_mib":bank.numel()*bank.element_size()/2**20}
    print(key, round(row["auroc_img"],3), round(auroc_pix,3), round(pro,3), flush=True)
    return row, threshold_rows, predictions


def run_category(category, directory):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    normal = sorted((directory/"train"/"good").glob("*.png"))
    assert len(normal) >= 30, directory
    order = np.random.default_rng(SEED).permutation(len(normal))
    ncal = (len(normal)+4)//5
    images = torch.stack([load_image(normal[i]) for i in order])
    cal, train = images[:ncal], images[ncal:]
    files = sorted((directory/"test").glob("*/*.png"))
    test = torch.stack([load_image(file) for file in files])
    types = [file.parent.name for file in files]
    labels = np.asarray([kind != "good" for kind in types])
    masks = []
    for file, kind in zip(files, types):
        if kind == "good":
            masks.append(np.zeros((PIXELS, PIXELS), dtype=bool))
        else:
            with Image.open(directory/"ground_truth"/kind/(file.stem+"_mask.png")) as mask:
                masks.append(np.asarray(mask.convert("L").resize((PIXELS,PIXELS),Image.Resampling.NEAREST))>0)
    args = cal, test, labels, np.stack(masks), files, types
    rows, thresholds, predictions = [], [], []
    for method in ("CAE", "PaDiM", "PatchCore"):
        model = make_model(method)
        fit_model(method, model, train)
        full_bank = model.memory_bank if method == "PatchCore" else None
        if full_bank is not None:
            # One greedy ordering gives nested subsets and an identical reference bank.
            indices = KCenterGreedy(full_bank, .25).select_coreset_idxs()
        for ratio in ((.01,.10,.25,1.) if full_bank is not None else (0.,)):
            if full_bank is not None:
                model.memory_bank = full_bank if ratio == 1 else full_bank[indices[:int(len(full_bank)*ratio)]]
            row, operating, samples = evaluate(category, method, ratio, model, *args)
            rows.append(row)
            thresholds.extend(operating)
            predictions.extend(samples)
        del model, full_bank
        gc.collect()
    for suffix, records in (("results",rows),("thresholds",thresholds),("predictions",predictions)):
        write_csv(OUT / "parts" / f"{category}_{suffix}.csv",records)


def category_path(category):
    for directory in (ROOT/"data"/category, ROOT/".mirror"/category,
                      ROOT.parent/"PFE_Inspection_Visuelle_MATLAB_R2018a"/"data"/category):
        if (directory/"train"/"good").is_dir():
            return directory
    raise FileNotFoundError(category)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=CATEGORIES)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for directory in ("checkpoints","maps","parts"):
        (OUT/directory).mkdir(parents=True, exist_ok=True)
    for category in args.categories:
        if not (OUT/"parts"/f"{category}_results.csv").is_file():
            run_category(category, category_path(category))
        for suffix in ("results","thresholds","predictions"):
            rows = []
            for path in sorted((OUT/"parts").glob(f"*_{suffix}.csv")):
                with path.open(newline="",encoding="utf-8") as handle:
                    rows.extend(csv.DictReader(handle))
            if rows:
                write_csv(OUT/f"{suffix}.csv", rows)


if __name__ == "__main__":
    main()