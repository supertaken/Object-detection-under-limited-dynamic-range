#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Part 1 - detector architecture and training (float first layer).

This is a self-contained script. It can:
  * convert VOC2007 into a 320x320 person/car dataset;
  * build Faster R-CNN ResNet-50-FPN V2 with a 3-class head;
  * train the full network (the first layer is still floating point);
  * save models/float_model.pth.

Examples
--------
python 01_train_network.py prepare --voc-root data/VOCdevkit/VOC2007 --out data/voc320
python 01_train_network.py summary
python 01_train_network.py train --data data/voc320 --epochs 8 --batch 8
"""
from __future__ import annotations

import argparse
import json
import random
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF

NUM_CLASSES = 3
WANTED = {"person": 0, "car": 1}
SIZE = 320
MEAN = np.array([0.0, 0.0, 0.0], np.float32)  # not used; kept for readability


# --------------------------------------------------------------------- data
def letterbox(img: Image.Image, size: int = SIZE):
    w, h = img.size
    s = size / max(w, h)
    nw, nh = int(round(w * s)), int(round(h * s))
    im = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas.paste(im, (ox, oy))
    return canvas, s, ox, oy


def parse_voc(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    rows = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        if name_el is None or name_el.text is None:
            continue
        name = name_el.text.strip().lower()
        if name not in WANTED:
            continue
        box = obj.find("bndbox")
        x1 = float(box.find("xmin").text)
        y1 = float(box.find("ymin").text)
        x2 = float(box.find("xmax").text)
        y2 = float(box.find("ymax").text)
        rows.append([WANTED[name], x1, y1, x2, y2])
    return rows


def prepare_voc(voc_root: str, out: str, size: int, val_ratio: float):
    voc = Path(voc_root)
    dst = Path(out)
    for split in ("train", "val"):
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)

    ids = []
    for split in ("trainval", "test"):
        p = voc / "ImageSets" / "Main" / f"{split}.txt"
        if p.exists():
            ids += [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    ids = sorted(set(ids))
    if not ids:
        raise SystemExit(f"no VOC image ids found under {voc}")

    rng = np.random.default_rng(0)
    order = rng.permutation(len(ids))
    n_val = max(1, int(round(len(ids) * val_ratio)))
    val_ids = {ids[i] for i in order[:n_val]}

    labels = {}
    n_box = 0
    for k, image_id in enumerate(ids):
        ann = voc / "Annotations" / f"{image_id}.xml"
        img_path = voc / "JPEGImages" / f"{image_id}.jpg"
        if not (ann.exists() and img_path.exists()):
            continue
        rows = parse_voc(ann)
        if not rows:
            continue
        img = Image.open(img_path).convert("RGB")
        canvas, s, ox, oy = letterbox(img, size)
        scaled = []
        for c, x1, y1, x2, y2 in rows:
            scaled.append([
                c,
                round(x1 * s + ox, 1), round(y1 * s + oy, 1),
                round(x2 * s + ox, 1), round(y2 * s + oy, 1),
            ])
        split = "val" if image_id in val_ids else "train"
        name = f"{split}_{k:05d}.jpg"
        canvas.save(dst / "images" / split / name, quality=95)
        labels[name] = scaled
        n_box += len(scaled)
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(ids)}")

    (dst / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    n_tr = len(list((dst / "images" / "train").glob("*.jpg")))
    n_va = len(list((dst / "images" / "val").glob("*.jpg")))
    print(f"done: train={n_tr} val={n_va} boxes={n_box} -> {dst}")


class DetectionDataset(Dataset):
    """images/<split>/*.jpg + labels.json; flat images/ is split 80/20 if needed."""

    def __init__(self, root: str, split: str, train: bool):
        self.root = Path(root)
        self.split = split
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
def build_model(num_classes=NUM_CLASSES, pretrained=True):
    if pretrained:
        # torchvision enforces the 91-class head when COCO weights are loaded,
        # so build the COCO model first and then replace the predictor.
        model = fasterrcnn_resnet50_fpn_v2(
            weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
            weights_backbone=None,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    else:
        model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None,
                                           num_classes=num_classes)
    model.transform.min_size = (SIZE,)
    model.transform.max_size = SIZE
    return model


def load_state(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    state = ck.get("model", ck)
    model.load_state_dict(state)
    return ck


def describe(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    conv1 = model.backbone.body.conv1
    print("Architecture : Faster R-CNN ResNet-50-FPN V2")
    print(f"First layer  : Conv2d{tuple(conv1.weight.shape)} stride={conv1.stride} padding={conv1.padding}")
    print(f"Classes      : {model.roi_heads.box_predictor.cls_score.out_features} (background/person/car)")
    print(f"Input size   : {SIZE}x{SIZE}")
    print(f"Parameters   : {total/1e6:.2f} M total, {trainable/1e6:.2f} M trainable")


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

    model = build_model(NUM_CLASSES, pretrained=not args.init)
    if args.init:
        load_state(model, args.init)
        print("initialized from", args.init)
    describe(model)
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
                    "stage": "float",
                    "epoch": epoch,
                    "report": report,
                }, out / "float_model.pth")
                print(f"  saved: {out / 'float_model.pth'}")

    (out / "float_train_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done, best mAP@0.5={best*100:.2f}")


# --------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description="Part 1: detector architecture and training")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="VOC2007 -> 320x320 person/car dataset")
    p.add_argument("--voc-root", required=True)
    p.add_argument("--out", default="data/voc320")
    p.add_argument("--size", type=int, default=SIZE)
    p.add_argument("--val-ratio", type=float, default=0.16)

    t = sub.add_parser("train", help="train the full detector with a float first layer")
    t.add_argument("--data", default="data/voc320")
    t.add_argument("--init", default=None, help="optional checkpoint to initialize")
    t.add_argument("--out", default="models")
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--eval-every", type=int, default=2)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--seed", type=int, default=0)

    sub.add_parser("summary", help="print the architecture without training")

    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare_voc(args.voc_root, args.out, args.size, args.val_ratio)
    elif args.cmd == "train":
        train(args)
    else:
        describe(build_model(NUM_CLASSES, pretrained=False))


if __name__ == "__main__":
    main()
