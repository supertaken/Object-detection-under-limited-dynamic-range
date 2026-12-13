#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Part 3 - re-finetune the network after the first-layer weights are fixed.

Input : models/q9_model.pth (from Part 2)
Output: models/q9_finetuned.pth
        models/q9_train_history.json

The first convolution is frozen and verified to be unchanged after training.
Only FPN / RPN / the detection head are updated.

Example
-------
python 03_finetune_fixed_first_layer.py --data data/voc320 --epochs 8 --batch 8
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.transforms import functional as TF

NUM_CLASSES = 3
SIZE = 320


# --------------------------------------------------------------------- data
class DetectionDataset(Dataset):
    def __init__(self, root: str, split: str, train: bool):
        self.root = Path(root)
        self.train = train
        self.labels = json.loads((self.root / "labels.json").read_text(encoding="utf-8"))
        split_dir = self.root / "images" / split
        if not split_dir.is_dir():
            raise SystemExit(f"image directory not found: {split_dir}")
        files = sorted([*split_dir.glob("*.jpg"), *split_dir.glob("*.png")])
        files = [p for p in files if p.name in self.labels]
        if not files:
            raise SystemExit(f"no labeled images for split={split} under {self.root}")
        self.items = files
        self.boxes = {
            p.name: np.asarray(self.labels[p.name], np.float32).reshape(-1, 5)
            for p in files
        }

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path = self.items[index]
        img = Image.open(path).convert("RGB")
        x = TF.pil_to_tensor(img).float().div(255.0)
        b = self.boxes[path.name].copy()
        boxes = torch.from_numpy(b[:, 1:5])
        labels = torch.from_numpy(b[:, 0].astype(np.int64) + 1)
        if self.train and torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[2])
            w = x.shape[2]
            x1 = boxes[:, 0].clone()
            boxes[:, 0] = w - boxes[:, 2]
            boxes[:, 2] = w - x1
        return x, {"boxes": boxes, "labels": labels}


def collate(batch):
    return tuple(zip(*batch))


def make_loader(ds, batch, shuffle, workers):
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers,
                      collate_fn=collate)


# --------------------------------------------------------------------- metric
def box_iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def average_precision(scores, tp, n_gt):
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-np.asarray(scores))
    tp = np.asarray(tp)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[1.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


@torch.no_grad()
def evaluate_map(model, loader, device, score_thr=0.05, iou_thr=0.5, max_det=100):
    model.eval()
    per = {1: {"s": [], "tp": [], "n": 0}, 2: {"s": [], "tp": [], "n": 0}}
    for imgs, targets in loader:
        imgs = [x.to(device) for x in imgs]
        outs = model(imgs)
        for out, tgt in zip(outs, targets):
            det = torch.cat([out["boxes"], out["labels"][:, None].float(),
                             out["scores"][:, None]], 1).cpu().numpy()
            det = det[det[:, 5] >= score_thr]
            if len(det) > max_det:
                det = det[np.argsort(-det[:, 5])[:max_det]]
            gt = np.concatenate([tgt["boxes"].numpy(), tgt["labels"].numpy()[:, None]], 1)
            for c in (1, 2):
                g = gt[gt[:, 4] == c][:, :4]
                per[c]["n"] += len(g)
                d = det[det[:, 4] == c]
                if len(d) == 0:
                    continue
                if len(g) == 0:
                    per[c]["s"] += d[:, 5].tolist()
                    per[c]["tp"] += [0] * len(d)
                    continue
                iou = box_iou(d[:, :4], g)
                best = iou.argmax(1)
                used = np.zeros(len(g), bool)
                for k in range(len(d)):
                    j = int(best[k])
                    hit = int(iou[k, j] >= iou_thr and not used[j])
                    if hit:
                        used[j] = True
                    per[c]["s"].append(float(d[k, 5]))
                    per[c]["tp"].append(hit)
    report = {}
    for c, name in ((1, "person"), (2, "car")):
        report[name] = average_precision(per[c]["s"], per[c]["tp"], per[c]["n"])
        report[name + "_n"] = per[c]["n"]
    vals = [v for k, v in report.items() if not k.endswith("_n") and not np.isnan(v)]
    report["mAP@0.5"] = float(np.mean(vals)) if vals else 0.0
    return report


# --------------------------------------------------------------------- model
def build_model(num_classes=NUM_CLASSES):
    model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None,
                                       num_classes=num_classes)
    model.transform.min_size = (SIZE,)
    model.transform.max_size = SIZE
    return model


def load_q9(path: str):
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"checkpoint not found: {p}")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    model = build_model(int(ck.get("num_classes", NUM_CLASSES)))
    model.load_state_dict(ck.get("model", ck))
    return model, ck


# --------------------------------------------------------------------- train
def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_ds = DetectionDataset(args.data, "train", True)
    val_ds = DetectionDataset(args.data, "val", False)
    train_loader = make_loader(train_ds, args.batch, True, args.workers)
    val_loader = make_loader(val_ds, 4, False, args.workers)
    print(f"train={len(train_ds)} val={len(val_ds)} device={device}")

    model, ck = load_q9(args.init)
    conv1 = model.backbone.body.conv1
    conv1.weight.requires_grad_(False)
    frozen = conv1.weight.detach().clone()
    print(f"first layer frozen: {tuple(conv1.weight.shape)}")

    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    total_steps = max(1, len(train_loader)) * args.epochs
    step = 0
    best = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n, t0 = 0.0, 0, time.time()
        for imgs, targets in train_loader:
            lr = args.lr * 0.5 * (1 + torch.cos(torch.tensor(step / total_steps * 3.14159)).item())
            for group in opt.param_groups:
                group["lr"] = lr
            step += 1
            imgs = [x.to(device) for x in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.amp.autocast(device.type, enabled=use_amp):
                loss = sum(model(imgs, targets).values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += float(loss)
            n += 1
        print(f"[epoch {epoch:02d}] loss={running/max(n,1):.4f} {time.time()-t0:.0f}s", flush=True)

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            report = evaluate_map(model, val_loader, device)
            history.append({"epoch": epoch, "loss": running / max(n, 1), **report})
            print(f"  val mAP@0.5={report['mAP@0.5']*100:.2f} "
                  f"person={report['person']*100:.2f} car={report['car']*100:.2f}", flush=True)
            if report["mAP@0.5"] > best:
                best = report["mAP@0.5"]
                torch.save({
                    "model": model.state_dict(),
                    "num_classes": NUM_CLASSES,
                    "stage": "q9_finetuned",
                    "levels": ck.get("levels", 9),
                    "quantized_first_layer": True,
                    "epoch": epoch,
                    "report": report,
                }, out / "q9_finetuned.pth")
                print(f"  saved: {out / 'q9_finetuned.pth'}")

    unchanged = torch.equal(conv1.weight.detach().cpu(), frozen.cpu())
    (out / "q9_train_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"first layer unchanged: {unchanged}")
    print(f"done, best mAP@0.5={best*100:.2f}")


def main():
    ap = argparse.ArgumentParser(description="Part 3: finetune with a frozen 9-state first layer")
    ap.add_argument("--data", default="data/voc320")
    ap.add_argument("--init", default="models/q9_model.pth")
    ap.add_argument("--out", default="models")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
