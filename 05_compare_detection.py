#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Part 5 - run detection on the paired LDR/HDR images and compare results.

Input : outputs/light/ (from Part 4) and a detector checkpoint.
Output: outputs/compare/comparison.json
        outputs/compare/summary.csv
        outputs/compare/images/  (optional)

For each original image and each of the four levels, the script records the
number of person/car detections, the best IoU with the focus box, and whether
the target is retained (IoU >= 0.5), separately for LDR and HDR.

Example
-------
python 05_compare_detection.py --light outputs/light --out outputs/compare
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

LEVELS = (1, 2, 3, 4)
COLORS = {1: (230, 60, 50), 2: (40, 170, 90)}
NAMES = {1: "person", 2: "car"}


def build_model(ckpt: str, device):
    path = Path(ckpt)
    if not path.is_file():
        raise SystemExit(
            f"checkpoint not found: {path}\n"
            "Place q9_finetuned.pth in models/ or pass --ckpt <path>."
        )
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = fasterrcnn_resnet50_fpn_v2(
        weights=None, weights_backbone=None, num_classes=int(ck.get("num_classes", 3)))
    model.load_state_dict(ck["model"])
    model.transform.min_size = (320,)
    model.transform.max_size = 320
    return model.eval().to(device)


@torch.no_grad()
def predict(model, path: Path, device, score_thr: float):
    img = Image.open(path).convert("RGB")
    x = torch.from_numpy(np.asarray(img, np.float32) / 255.0).permute(2, 0, 1).to(device)
    out = model([x])[0]
    dets = []
    for box, score, label in zip(out["boxes"].cpu().numpy(),
                                 out["scores"].cpu().numpy(),
                                 out["labels"].cpu().numpy()):
        if float(score) < score_thr or int(label) not in (1, 2):
            continue
        dets.append((int(label), float(score), [float(v) for v in box]))
    return img, dets


def iou_one(box, ref):
    x1 = max(box[0], ref[0]); y1 = max(box[1], ref[1])
    x2 = min(box[2], ref[2]); y2 = min(box[3], ref[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    b = max(0.0, ref[2] - ref[0]) * max(0.0, ref[3] - ref[1])
    return inter / max(a + b - inter, 1e-9)


def evaluate_group(img: Image.Image, dets, focus):
    counts = {1: 0, 2: 0}
    best_iou = 0.0
    best_score = 0.0
    for label, score, box in dets:
        counts[label] += 1
        if focus is not None:
            v = iou_one(box, focus)
            if v > best_iou:
                best_iou = v
                best_score = score
    return {
        "detections": len(dets),
        "person": counts[1],
        "car": counts[2],
        "max_iou": float(best_iou),
        "target_score": float(best_score),
        "retained": bool(best_iou >= 0.5) if focus is not None else False,
    }


def draw_boxes(img: Image.Image, dets, title: str):
    im = img.copy()
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arial.ttf", max(12, im.size[0] // 45))
    except Exception:
        font = ImageFont.load_default()
    for label, score, box in dets:
        color = COLORS[label]
        d.rectangle(box, outline=color, width=max(2, im.size[0] // 250))
        d.text((box[0] + 3, max(0, box[1] - 18)),
               f"{NAMES[label]} {score:.2f}", fill=color, font=font)
    d.rectangle([0, 0, im.size[0], 26], fill=(0, 0, 0))
    d.text((6, 4), title, fill=(255, 255, 255), font=font)
    return im


def main():
    ap = argparse.ArgumentParser(description="Part 5: compare detection on LDR/HDR pairs")
    ap.add_argument("--light", default="outputs/light")
    ap.add_argument("--ckpt", default="models/q9_finetuned.pth")
    ap.add_argument("--out", default="outputs/compare")
    ap.add_argument("--score", type=float, default=0.5)
    ap.add_argument("--save-images", action="store_true")
    args = ap.parse_args()

    root = Path(args.light)
    stats_path = root / "stats.json"
    if not stats_path.is_file():
        raise SystemExit(f"stats.json not found: {stats_path}\nRun 04_make_ldr_hdr.py first.")
    records = json.loads(stats_path.read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.save_images:
        (out / "images").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.ckpt, device)

    per_image = {}
    for rec in records:
        name = rec["name"]
        focus = rec.get("focus")
        row = {"mode": rec.get("mode"), "focus": focus, "levels": {}}
        for level in LEVELS:
            pair = {}
            for kind in ("ldr", "hdr"):
                path = root / f"L{level}_{kind}" / f"{name}.jpg"
                if not path.is_file():
                    continue
                img, dets = predict(model, path, device, args.score)
                pair[kind] = evaluate_group(img, dets, focus)
                if args.save_images:
                    title = f"{kind.upper()}  L{level}"
                    draw_boxes(img, dets, title).save(out / "images" / f"{name}_L{level}_{kind}.jpg",
                                                     quality=92)
            if "ldr" in pair and "hdr" in pair:
                pair["delta_detections"] = pair["hdr"]["detections"] - pair["ldr"]["detections"]
                pair["delta_iou"] = pair["hdr"]["max_iou"] - pair["ldr"]["max_iou"]
            row["levels"][str(level)] = pair
        per_image[name] = row
        print(f"{name:24s} " + " ".join(
            f"L{k}:{row['levels'].get(str(k), {}).get('ldr', {}).get('detections', '-')}"
            f"/{row['levels'].get(str(k), {}).get('hdr', {}).get('detections', '-')}"
            for k in LEVELS))

    summary = {}
    for level in LEVELS:
        key = str(level)
        ldr_keep = hdr_keep = n = 0
        ldr_det = hdr_det = ldr_person = hdr_person = ldr_car = hdr_car = 0
        ldr_iou = hdr_iou = 0.0
        for row in per_image.values():
            pair = row["levels"].get(key, {})
            if "ldr" not in pair or "hdr" not in pair:
                continue
            n += 1
            ldr, hdr = pair["ldr"], pair["hdr"]
            ldr_det += ldr["detections"]; hdr_det += hdr["detections"]
            ldr_person += ldr["person"]; hdr_person += hdr["person"]
            ldr_car += ldr["car"]; hdr_car += hdr["car"]
            ldr_keep += int(ldr["retained"]); hdr_keep += int(hdr["retained"])
            ldr_iou += ldr["max_iou"]; hdr_iou += hdr["max_iou"]
        summary[key] = {
            "n_images": n,
            "ldr_detections": ldr_det,
            "hdr_detections": hdr_det,
            "ldr_person": ldr_person,
            "hdr_person": hdr_person,
            "ldr_car": ldr_car,
            "hdr_car": hdr_car,
            "ldr_retained": ldr_keep,
            "hdr_retained": hdr_keep,
            "ldr_retention": ldr_keep / n if n else 0.0,
            "hdr_retention": hdr_keep / n if n else 0.0,
            "delta_retention": (hdr_keep - ldr_keep) / n if n else 0.0,
            "ldr_mean_iou": ldr_iou / n if n else 0.0,
            "hdr_mean_iou": hdr_iou / n if n else 0.0,
        }

    result = {"light_root": str(root), "score_threshold": args.score,
              "per_image": per_image, "summary": summary}
    (out / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["level", "n", "ldr_det", "hdr_det", "ldr_person", "hdr_person",
                         "ldr_car", "hdr_car", "ldr_retained", "hdr_retained",
                         "ldr_retention", "hdr_retention", "delta_retention",
                         "ldr_mean_iou", "hdr_mean_iou"])
        for level in LEVELS:
            s = summary[str(level)]
            writer.writerow([level, s["n_images"], s["ldr_detections"], s["hdr_detections"],
                             s["ldr_person"], s["hdr_person"], s["ldr_car"], s["hdr_car"],
                             s["ldr_retained"], s["hdr_retained"],
                             f"{s['ldr_retention']:.4f}", f"{s['hdr_retention']:.4f}",
                             f"{s['delta_retention']:.4f}",
                             f"{s['ldr_mean_iou']:.4f}", f"{s['hdr_mean_iou']:.4f}"])

    print("\nlevel   n   LDR_det  HDR_det  LDR_keep  HDR_keep  delta")
    for level in LEVELS:
        s = summary[str(level)]
        print(f"L{level}     {s['n_images']:2d}   {s['ldr_detections']:7d}  {s['hdr_detections']:7d}"
              f"  {s['ldr_retention']*100:7.1f}%  {s['hdr_retention']*100:7.1f}%"
              f"  {s['delta_retention']*100:+6.1f} pp")
    print("\nsaved:", out / "comparison.json")
    print("saved:", out / "summary.csv")


if __name__ == "__main__":
    main()
