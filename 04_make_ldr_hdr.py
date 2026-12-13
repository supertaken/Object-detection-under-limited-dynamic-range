#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Part 4 - build LDR/HDR pairs from the same input images.

Input : a folder of images (and optionally a detector checkpoint used only to
        place the light spot on the most confident target).
Output: outputs/light/L1_ldr ... L4_hdr/ and outputs/light/stats.json

For each image the script keeps one fixed exposure and creates four glare
levels. LDR clips the normalized linear scene to [0,1]; HDR reconstructs the
clipped highlights / deep shadows from the pre-clipping log luminance.

Examples
--------
python 04_make_ldr_hdr.py --src data/our_images --out outputs/light
python 04_make_ldr_hdr.py --src data/our_images --out outputs/light --no-detector
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as VF
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

GAMMA = 2.2
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
LEVELS = {
    1: {"amp": 2.0, "sigma": 0.05, "label": "mild"},
    2: {"amp": 2.5, "sigma": 0.06, "label": "medium"},
    3: {"amp": 3.0, "sigma": 0.07, "label": "strong"},
    4: {"amp": 3.5, "sigma": 0.08, "label": "extreme"},
}


def blur(a: np.ndarray, sigma: float) -> np.ndarray:
    k = max(3, int(6 * sigma) | 1)
    t = torch.from_numpy(a.astype(np.float32))[None, None]
    return VF.gaussian_blur(t, kernel_size=[k, k], sigma=[sigma, sigma])[0, 0].numpy()


def illumination(h: int, w: int, cx: float, cy: float, mode: str, level: int):
    p = LEVELS[level]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sg = max(h, w) * p["sigma"]
    g = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sg * sg))
    if mode == "glare":
        m = 0.9 + (10 ** p["amp"]) * g
    else:
        m = 0.9 * (1.0 - 0.995 * g)
    return np.clip(m, 2e-3, None)


def process(img: Image.Image, cx: float, cy: float, mode: str, level: int):
    img = img.convert("RGB")
    w, h = img.size
    lin = np.power(np.asarray(img, np.float32) / 255.0, GAMMA)
    m = illumination(h, w, cx, cy, mode, level)

    # fixed exposure from the original scene
    s0 = max(float(np.percentile((lin * LUMA).sum(2), 60)) / 0.18, 1e-9)
    x = lin * m[..., None] / s0
    disp = np.clip(x, 0.0, 1.0) ** (1.0 / GAMMA)

    lum = (x * LUMA).sum(2)
    sat = x.max(axis=2) > 1.0
    dark = lum < 6e-3
    mask = np.clip(blur((sat | dark).astype(np.float32),
                        max(3.0, 0.01 * max(h, w))) * 1.5, 0, 1)

    lg = np.log10(np.clip(lum, 1e-7, None))
    hi_max = float(np.percentile(lg[sat], 99.5)) if sat.any() else 0.1
    t_hi = np.clip(lg / max(hi_max, 1e-6), 0, 1)
    lo_min = float(np.percentile(lg[dark], 0.5)) if dark.any() else -3.0
    t_lo = np.clip((lg - lo_min) / max(-2.3 - lo_min, 1e-6), 0, 1)
    target = np.where(sat, 0.52 + 0.46 * t_hi, 0.03 + 0.46 * t_lo)

    lum_disp = (disp * LUMA).sum(2)
    new_lum = lum_disp * (1 - mask) + target * mask
    hdr = np.clip(disp * (new_lum / np.clip(lum_disp, 1e-3, None))[..., None], 0, 1)

    ldr8 = np.clip(disp * 255, 0, 255).astype(np.uint8)
    hdr8 = np.clip(hdr * 255, 0, 255).astype(np.uint8)
    stats = {
        "sat_ratio": float(sat.mean()),
        "dark_ratio": float(dark.mean()),
        "repaired_ratio": float(mask.mean()),
        "mean_abs_diff": float(np.abs(hdr8.astype(np.int16) - ldr8.astype(np.int16)).mean()),
    }
    return ldr8, hdr8, stats


def build_detector(ckpt: str, device):
    path = Path(ckpt)
    if not path.is_file():
        raise SystemExit(
            f"detector checkpoint not found: {path}\n"
            "Use --no-detector for pure image processing, or pass --ckpt <path>."
        )
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = fasterrcnn_resnet50_fpn_v2(
        weights=None, weights_backbone=None, num_classes=int(ck.get("num_classes", 3)))
    model.load_state_dict(ck["model"])
    model.transform.min_size = (320,)
    model.transform.max_size = 320
    return model.eval().to(device)


@torch.no_grad()
def find_focus(model, img: Image.Image, device, threshold=0.3):
    x = torch.from_numpy(np.asarray(img, np.float32) / 255.0).permute(2, 0, 1).to(device)
    out = model([x])[0]
    best = None
    for box, score, label in zip(out["boxes"].cpu().numpy(),
                                 out["scores"].cpu().numpy(),
                                 out["labels"].cpu().numpy()):
        if int(label) not in (1, 2) or float(score) < threshold:
            continue
        if best is None or float(score) > best[1]:
            best = ([float(v) for v in box], float(score))
    return best


def main():
    ap = argparse.ArgumentParser(description="Part 4: LDR/HDR pair generation")
    ap.add_argument("--src", required=True, help="input image folder")
    ap.add_argument("--out", default="outputs/light")
    ap.add_argument("--ckpt", default="models/q9_finetuned.pth",
                    help="detector used only to place the spot")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--no-detector", action="store_true",
                    help="skip the detector and use a central focus box")
    ap.add_argument("--quality", type=int, default=96)
    args = ap.parse_args()

    src = Path(args.src)
    if not src.is_dir():
        raise SystemExit(f"input folder not found: {src}")
    files = sorted([*src.glob("*.jpg"), *src.glob("*.png"), *src.glob("*.jpeg")])
    if not files:
        raise SystemExit(f"no images found in {src}")

    out = Path(args.out)
    for level in LEVELS:
        for kind in ("ldr", "hdr"):
            (out / f"L{level}_{kind}").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = None if args.no_detector else build_detector(args.ckpt, device)

    records = []
    for i, path in enumerate(files):
        img = Image.open(path).convert("RGB")
        if max(img.size) > args.max_side:
            s = args.max_side / max(img.size)
            img = img.resize((int(img.size[0] * s), int(img.size[1] * s)), Image.Resampling.LANCZOS)
        w, h = img.size

        focus = None
        if detector is not None:
            focus = find_focus(detector, img, device)
        if focus is None:
            # central box: keeps the pipeline usable without a detector
            focus = ([0.3 * w, 0.3 * h, 0.7 * w, 0.7 * h], 0.0)
        cx, cy = (focus[0][0] + focus[0][2]) / 2, (focus[0][1] + focus[0][3]) / 2
        mode = "glare" if i % 2 == 0 else "dark"

        row = {
            "name": path.stem,
            "mode": mode,
            "width": w,
            "height": h,
            "focus": [float(v) for v in focus[0]],
            "focus_score": float(focus[1]),
            "levels": {},
        }
        for level in LEVELS:
            ldr, hdr, stats = process(img, cx, cy, mode, level)
            Image.fromarray(ldr).save(out / f"L{level}_ldr" / f"{path.stem}.jpg",
                                      quality=args.quality)
            Image.fromarray(hdr).save(out / f"L{level}_hdr" / f"{path.stem}.jpg",
                                      quality=args.quality)
            row["levels"][str(level)] = stats
        records.append(row)
        print(f"{path.name:28s} {mode:5s} " + " ".join(
            f"L{k}:{row['levels'][str(k)]['sat_ratio']*100:4.1f}%" for k in LEVELS), flush=True)

    (out / "stats.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done: {len(records)} images -> {out}")


if __name__ == "__main__":
    main()
