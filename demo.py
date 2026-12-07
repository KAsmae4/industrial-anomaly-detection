"""Inspect one image with a precomputed benchmark checkpoint."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from benchmark import CATEGORIES, OUT, ROOT, category_path, infer, load_image, make_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", choices=CATEGORIES, default="bottle")
    parser.add_argument("--method", choices=("CAE","PaDiM","PatchCore"), default="PatchCore")
    parser.add_argument("--ratio", type=float, default=.10)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path, default=OUT/"demo.png")
    args = parser.parse_args()
    torch.set_num_threads(2)
    ratio = args.ratio if args.method == "PatchCore" else 0
    key = f"{args.category}_{args.method}_{ratio:g}"
    saved = torch.load(OUT/"checkpoints"/(key+".pt"), map_location="cpu", weights_only=True)
    model = make_model(args.method, pretrained=False)
    model.load_state_dict(saved["state"])
    path = args.image
    if path is None:
        sample = ROOT / "samples" / args.category / "defect.png"
        if sample.is_file():
            path = sample
        else:
            path = next(p for p in sorted((category_path(args.category)/"test").glob("*/*.png"))
                        if p.parent.name != "good")
    score, maps, _ = infer(args.method, model, load_image(path)[None])
    scale = float(np.load(OUT/"maps"/(key+".npz"))["scale"])
    rgb = load_image(path,256).permute(1,2,0)
    status = "ANOMALY" if score[0] > saved["threshold"] else "NORMAL"
    fig, axes = plt.subplots(1,2,figsize=(7,4))
    for ax in axes:
        ax.imshow(rgb)
        ax.axis("off")
    overlay = axes[1].imshow(maps[0],extent=(-.5,255.5,255.5,-.5),cmap="inferno",
                             vmin=0,vmax=scale,alpha=.6,interpolation="bilinear")
    axes[0].set_title("Input")
    axes[1].set_title("Anomaly score map")
    fig.colorbar(overlay,ax=axes[1],fraction=.045,label="Local score")
    fig.suptitle(f"{args.category} | {args.method} | {status}\n"
                 f"Score {score[0]:.4g}   Threshold {saved['threshold']:.4g}")
    fig.savefig(args.output,dpi=150,bbox_inches="tight")
    print(status, f"{score[0]:.6g}", args.output)


if __name__ == "__main__":
    main()
