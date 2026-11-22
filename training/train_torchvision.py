"""Train torchvision two-stage / one-stage detectors with a ResNet-50-FPN backbone.

  retinanet   : RetinaNet (focal loss, one-stage)  <- main product detector (RetinaNet + ResNet)
  fasterrcnn  : Faster R-CNN (RPN + RoI head)       <- R-CNN family benchmark

Images are letterboxed to 512x512 exactly like the Java application.

usage: python training/train_torchvision.py --arch retinanet --epochs 12 [--bs 8] [--lr 0.01]
"""
from __future__ import annotations

import argparse
import csv
import math
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import common as C


class DetSet(Dataset):
    def __init__(self, split, train, size=C.IMG_SIZE, limit=0):
        self.items = C.list_split(split)
        if limit:
            self.items = self.items[:limit]
        self.train, self.size = train, size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ip, lp = self.items[i]
        img = Image.open(ip).convert("RGB")
        w, h = img.size
        canvas, s, px, py = C.letterbox(img, self.size)
        boxes, labels = [], []
        for c, poly in C.read_yolo_label(lp):
            x1, y1, x2, y2 = C.poly_box(poly)
            b = [x1 * w * s + px, y1 * h * s + py, x2 * w * s + px, y2 * h * s + py]
            if b[2] - b[0] >= 2 and b[3] - b[1] >= 2:
                boxes.append(b)
                labels.append(c + 1)  # 0 = background
        x = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1)
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if self.train:
            if torch.rand(1) < 0.5:  # horizontal flip
                x = x.flip(-1)
                boxes[:, [0, 2]] = self.size - boxes[:, [2, 0]]
            x = (x * (0.75 + 0.5 * torch.rand(1)) + 0.1 * (torch.rand(1) - 0.5)).clamp(0, 1)  # brightness/contrast
        return x, {"boxes": boxes, "labels": torch.tensor(labels, dtype=torch.int64)}


def build(arch: str, num_classes: int = 3, pretrained: bool = True):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn, retinanet_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.retinanet import RetinaNetClassificationHead
    kw = dict(min_size=C.IMG_SIZE, max_size=C.IMG_SIZE)
    if arch == "retinanet":
        m = retinanet_resnet50_fpn(weights="DEFAULT" if pretrained else None, weights_backbone=None if not pretrained else "DEFAULT", **kw)
        na = m.head.classification_head.num_anchors
        m.head.classification_head = RetinaNetClassificationHead(256, na, num_classes)
    elif arch == "fasterrcnn":
        m = fasterrcnn_resnet50_fpn(weights="DEFAULT" if pretrained else None, weights_backbone=None if not pretrained else "DEFAULT", **kw)
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, num_classes)
    else:
        raise ValueError(arch)
    return m


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    preds, gts = [], []
    for xs, ts in loader:
        out = model([x.to(dev) for x in xs])
        for o, t in zip(out, ts):
            preds.append([(b.tolist(), float(s), int(l) - 1) for b, s, l in zip(o["boxes"].cpu(), o["scores"].cpu(), o["labels"].cpu())])
            gts.append([(b.tolist(), int(l) - 1) for b, l in zip(t["boxes"], t["labels"])])
    return {"mAP50": C.mean_ap(preds, gts, thr=0.5),
            "mAP50_95": float(np.mean([C.mean_ap(preds, gts, thr=t) for t in np.arange(0.5, 0.96, 0.05)])),
            "AP_pothole": C.average_precision(preds, gts, 0), "AP_crack": C.average_precision(preds, gts, 1)}


def collate(b):
    return tuple(zip(*b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="retinanet", choices=["retinanet", "fasterrcnn"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="use only N images per split (smoke test)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    C.ensure_dirs()
    C.seed_everything(a.seed)
    dev = C.device()
    model = build(a.arch, pretrained=not a.no_pretrained).to(dev)
    tr = DataLoader(DetSet("train", True, limit=a.limit), batch_size=a.bs, shuffle=True, num_workers=a.workers, collate_fn=collate)
    va = DataLoader(DetSet("val", False, limit=a.limit), batch_size=a.bs, num_workers=a.workers, collate_fn=collate)
    te = DataLoader(DetSet("test", False, limit=a.limit), batch_size=a.bs, num_workers=a.workers, collate_fn=collate)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=1e-4)
    steps = a.epochs * max(1, len(tr))
    warm = min(300, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    out = C.RUNS / "torchvision" / a.arch
    out.mkdir(parents=True, exist_ok=True)
    log = out / "log.csv"
    if log.exists():
        log.unlink()
    best, t0 = -1.0, time.time()
    for ep in range(a.epochs):
        model.train()
        tot, n = 0.0, 0
        for xs, ts in tr:
            xs = [x.to(dev) for x in xs]
            ts = [{k: v.to(dev) for k, v in t.items()} for t in ts]
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                losses = model(xs, ts)
                loss = sum(losses.values())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            n += 1
        m = evaluate(model, va, dev)
        row = {"epoch": ep + 1, "train_loss": round(tot / max(1, n), 4), **{k: round(v, 4) for k, v in m.items()},
               "lr": opt.param_groups[0]["lr"], "minutes": round((time.time() - t0) / 60, 1)}
        C.append_csv_row(log, row)
        print(row, flush=True)
        if m["mAP50"] > best:
            best = m["mAP50"]
            torch.save(model.state_dict(), out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    m = evaluate(model, te, dev)
    res = {"model": f"{a.arch}_resnet50_fpn", "epochs": a.epochs, **{k: round(v, 4) for k, v in m.items()},
           "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2), "train_minutes": round((time.time() - t0) / 60, 1)}
    C.append_csv_row(C.RESULTS / "torchvision_runs.csv", res)
    with open(C.RESULTS / "torchvision_runs.csv") as f:
        rows = list(csv.DictReader(f))
    md = ["# torchvision detectors (Python validator, test split)", "", "| " + " | ".join(rows[0].keys()) + " |",
          "|" + "---|" * len(rows[0])] + ["| " + " | ".join(r.values()) + " |" for r in rows]
    C.write_md("04_torchvision.md", "\n".join(md) + "\n")
    plot_log(log, a.arch)
    print("test:", res)


def plot_log(log, arch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(log) as f:
        rows = list(csv.DictReader(f))
    ep = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(ep, [float(r["train_loss"]) for r in rows]); ax[0].set_title(f"{arch} training loss"); ax[0].set_xlabel("epoch")
    ax[1].plot(ep, [float(r["mAP50"]) for r in rows], label="val mAP@.5")
    ax[1].plot(ep, [float(r["mAP50_95"]) for r in rows], label="val mAP@.5:.95"); ax[1].legend(); ax[1].set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(C.FIGS / f"{arch}_training.png", dpi=120)


if __name__ == "__main__":
    main()
