#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Part 2 - converge the first-layer weights to nine states and export them.

Input : models/float_model.pth (produced by 01_train_network.py)
Output: models/q9_model.pth
        models/quant_info.json
        models/conv1_weights.json

The first convolution of Faster R-CNN is quantized per output channel to the
fixed integer states -4 ... +4. The rest of the network is unchanged.

Example
-------
python 02_quantize_first_layer.py --ckpt models/float_model.pth --out models
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

LEVELS = 9
QMAX = (LEVELS - 1) // 2


def load_model(ckpt: str):
    path = Path(ckpt)
    if not path.is_file():
        raise SystemExit(f"checkpoint not found: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    num_classes = int(ck.get("num_classes", 3))
    model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None,
                                       num_classes=num_classes)
    model.load_state_dict(ck.get("model", ck))
    model.transform.min_size = (320,)
    model.transform.max_size = 320
    return model, num_classes


def quantize_first_layer(weight: torch.Tensor, n_scale: int = 400):
    """Per-output-channel scale search to the fixed states -4 ... +4."""
    w = weight.detach().cpu().numpy()
    out = np.zeros_like(w)
    scales, qs = [], []
    for o in range(w.shape[0]):
        v = w[o].ravel()
        amax = float(np.abs(v).max())
        best_scale, best_err = 1.0, float("inf")
        for s in np.geomspace(max(amax / 60.0, 1e-4), max(amax * 1.5, 1e-3), n_scale):
            q = np.clip(np.round(v / s), -QMAX, QMAX)
            err = float(np.sum((q * s - v) ** 2))
            if err < best_err:
                best_scale, best_err = float(s), err
        q = np.clip(np.round(v / best_scale), -QMAX, QMAX)
        out[o] = (q * best_scale).reshape(w[o].shape)
        scales.append(best_scale)
        qs.append(q.reshape(w[o].shape))
    rel = float(np.linalg.norm(out - w) / max(np.linalg.norm(w), 1e-12))
    q = np.stack(qs).astype(np.int16)
    return torch.from_numpy(out).to(weight.dtype), scales, q, rel


def main():
    ap = argparse.ArgumentParser(description="Part 2: fixed 9-state first-layer quantization")
    ap.add_argument("--ckpt", default="models/float_model.pth")
    ap.add_argument("--out", default="models")
    args = ap.parse_args()

    model, num_classes = load_model(args.ckpt)
    conv1 = model.backbone.body.conv1
    w0 = conv1.weight.data.clone()
    wq, scales, q, rel = quantize_first_layer(w0)
    conv1.weight.data.copy_(wq)
    conv1.weight.requires_grad_(False)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "num_classes": num_classes,
        "stage": "q9",
        "levels": LEVELS,
        "quantized_first_layer": True,
    }, out / "q9_model.pth")

    counts = {int(v): int((q == v).sum()) for v in range(-QMAX, QMAX + 1)}
    zero_ratio = float((q == 0).mean())
    info = {
        "layer": "backbone.body.conv1",
        "weight_shape": list(w0.shape),
        "levels": LEVELS,
        "qmax": QMAX,
        "rel_weight_error": rel,
        "max_abs_error": float((wq - w0).abs().max()),
        "mean_abs_error": float((wq - w0).abs().mean()),
        "per_channel_scale": scales,
        "state_counts": counts,
        "zero_ratio": zero_ratio,
        "source_checkpoint": str(Path(args.ckpt)),
    }
    (out / "quant_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    (out / "conv1_weights.json").write_text(json.dumps({
        "q": q.tolist(),
        "scale": scales,
        "shape": list(q.shape),
    }, ensure_ascii=False), encoding="utf-8")

    print(f"quantized {LEVELS} states: relative L2 error = {rel*100:.2f}%")
    print("state counts:", counts)
    print(f"zero ratio: {zero_ratio*100:.1f}%")
    print("saved:", out / "q9_model.pth")
    print("saved:", out / "quant_info.json")
    print("saved:", out / "conv1_weights.json")


if __name__ == "__main__":
    main()
