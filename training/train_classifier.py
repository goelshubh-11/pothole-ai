"""Damage-type classification on image crops (intact / pothole / crack) - CNN benchmark.

Compares ImageNet-pretrained ResNet-18 and GoogLeNet, and runs the ablations used in the report:
augmentation on/off, optimiser (SGD / momentum / Nesterov / Adam), low-data regime and
GAN/VAE synthetic augmentation.

usage:
  python training/train_classifier.py --arch resnet18
  python training/train_classifier.py --arch googlenet
  python training/train_classifier.py --arch resnet18 --no-aug --tag no_aug
  python training/train_classifier.py --arch resnet18 --train-frac 0.1 --synthetic vae --tag low_data_vae
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

import common as C

CROPS = C.PROCESSED / "crops"
SYN = C.PROCESSED / "synthetic"
LABELS = ["intact", "pothole", "crack"]
SIDE = 96


def build_crops(seed=42, intact_per_image=1):
    """Crops of every labelled instance (+ intact road crops with no overlap) from the leakage-safe splits."""
    if (CROPS / "done").exists():
        return
    rng = np.random.default_rng(seed)
    from prepare_data import rasterize
    for split in ("train", "val", "test"):
        for ip, lp in C.list_split(split):
            img = Image.open(ip).convert("RGB")
            w, h = img.size
            polys = C.read_yolo_label(lp)
            for k, (c, p) in enumerate(polys):
                x1, y1, x2, y2 = C.poly_box(p)
                if (x2 - x1) * w < 12 or (y2 - y1) * h < 12:
                    continue
                cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 1.15
                box = (max(0, (cx - s / 2) * w), max(0, (cy - s / 2) * h), min(w, (cx + s / 2) * w), min(h, (cy + s / 2) * h))
                save(img.crop(box), split, LABELS[c + 1], f"{ip.stem}_{k}")
            mask = rasterize(polys, 64, 64)
            for j in range(intact_per_image):
                for _ in range(15):
                    s = rng.uniform(0.15, 0.35)
                    x0, y0 = rng.uniform(0, 1 - s), rng.uniform(0, 1 - s)
                    if not mask[int(y0 * 64):int((y0 + s) * 64) + 1, int(x0 * 64):int((x0 + s) * 64) + 1].any():
                        save(img.crop((x0 * w, y0 * h, (x0 + s) * w, (y0 + s) * h)), split, "intact", f"{ip.stem}_i{j}")
                        break
    (CROPS / "done").write_text("ok")


def save(im, split, label, name):
    d = CROPS / split / label
    d.mkdir(parents=True, exist_ok=True)
    im.resize((SIDE, SIDE), Image.BILINEAR).save(d / f"{name}.jpg", quality=92)


def list_crops(root: Path):
    out = []
    for i, lab in enumerate(LABELS):
        out += [(p, i) for p in sorted((root / lab).glob("*.jpg")) + sorted((root / lab).glob("*.png"))]
    return out


class CropSet(Dataset):
    MEAN, STD = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]

    def __init__(self, items, aug):
        self.items, self.aug = items, aug

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        x = torch.from_numpy(np.asarray(Image.open(p).convert("RGB").resize((SIDE, SIDE)), dtype=np.float32) / 255).permute(2, 0, 1)
        if self.aug:
            if torch.rand(1) < 0.5:
                x = x.flip(-1)
            if torch.rand(1) < 0.5:
                x = x.flip(-2)
            k = int(torch.randint(0, 4, (1,)))
            x = torch.rot90(x, k, (1, 2))
            x = (x * (0.7 + 0.6 * torch.rand(1)) + 0.15 * (torch.rand(1) - 0.5)).clamp(0, 1)
        return (x - self.MEAN) / self.STD, y


def model_for(arch, n=3):
    import torchvision.models as tvm
    if arch == "resnet18":
        try:
            m = tvm.resnet18(weights="DEFAULT")
        except Exception:
            m = tvm.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, n)
    elif arch == "googlenet":
        try:
            m = tvm.googlenet(weights="DEFAULT")
        except Exception:
            m = tvm.googlenet(weights=None, aux_logits=False, init_weights=True)
        m.aux_logits = False
        m.aux1 = m.aux2 = None
        m.fc = nn.Linear(m.fc.in_features, n)
    else:
        raise ValueError(arch)
    return m


def run_epoch(m, loader, dev, opt=None):
    m.train(opt is not None)
    tot, correct, n, ys, ps = 0.0, 0, 0, [], []
    with torch.set_grad_enabled(opt is not None):
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            out = m(x)
            if isinstance(out, tuple):
                out = out[0]
            loss = nn.functional.cross_entropy(out, y)
            if opt:
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot += loss.item() * len(y)
            p = out.argmax(1)
            correct += (p == y).sum().item()
            n += len(y)
            ys += y.tolist()
            ps += p.tolist()
    return tot / max(1, n), correct / max(1, n), ys, ps


def macro_f1(ys, ps, k=3):
    f = []
    for c in range(k):
        tp = sum(1 for y, p in zip(ys, ps) if y == c and p == c)
        fp = sum(1 for y, p in zip(ys, ps) if y != c and p == c)
        fn = sum(1 for y, p in zip(ys, ps) if y == c and p != c)
        f.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "googlenet"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--optimizer", default="momentum", choices=["sgd", "momentum", "nesterov", "adam"])
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--synthetic", default="", choices=["", "vae", "gan"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    C.ensure_dirs()
    C.seed_everything(a.seed)
    build_crops()
    dev = C.device()
    train = list_crops(CROPS / "train")
    if a.train_frac < 1:
        rng = np.random.default_rng(a.seed)
        train = [train[i] for i in sorted(rng.choice(len(train), max(30, int(len(train) * a.train_frac)), replace=False))]
    n_real = len(train)
    if a.synthetic:
        train += list_crops(SYN / a.synthetic)
    tr = DataLoader(CropSet(train, not a.no_aug), batch_size=a.bs, shuffle=True, num_workers=a.workers)
    va = DataLoader(CropSet(list_crops(CROPS / "val"), False), batch_size=a.bs, num_workers=a.workers)
    te = DataLoader(CropSet(list_crops(CROPS / "test"), False), batch_size=a.bs, num_workers=a.workers)
    m = model_for(a.arch).to(dev)
    if a.optimizer == "adam":
        opt = torch.optim.Adam(m.parameters(), lr=a.lr / 10)
    else:
        opt = torch.optim.SGD(m.parameters(), lr=a.lr, momentum=0 if a.optimizer == "sgd" else 0.9,
                              nesterov=a.optimizer == "nesterov", weight_decay=1e-4)
    tag = a.tag or f"{a.arch}_{a.optimizer}" + ("_noaug" if a.no_aug else "")
    out = C.RUNS / "classifier" / tag
    out.mkdir(parents=True, exist_ok=True)
    best, curve, t0 = -1, [], time.time()
    for ep in range(a.epochs):
        tl, ta, _, _ = run_epoch(m, tr, dev, opt)
        vl, vacc, _, _ = run_epoch(m, va, dev)
        curve.append((tl, ta, vl, vacc))
        print(f"{tag} epoch {ep + 1}: train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {vacc:.3f}", flush=True)
        if vacc > best:
            best = vacc
            torch.save(m.state_dict(), out / "best.pt")
    m.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    _, tacc, ys, ps = run_epoch(m, te, dev)
    t1 = time.perf_counter()
    with torch.no_grad():
        m.eval()
        x = torch.randn(1, 3, SIDE, SIDE, device=dev)
        for _ in range(20):
            m(x)
    lat = (time.perf_counter() - t1) / 20 * 1000
    cm = np.zeros((3, 3), dtype=int)
    for y, p in zip(ys, ps):
        cm[y, p] += 1
    row = {"run": tag, "arch": a.arch, "optimizer": a.optimizer, "augment": not a.no_aug, "train_real": n_real,
           "train_synthetic": len(train) - n_real, "epochs": a.epochs, "final_train_acc": round(curve[-1][1], 4),
           "best_val_acc": round(best, 4), "test_acc": round(tacc, 4), "test_macro_f1": round(macro_f1(ys, ps), 4),
           "params_M": round(sum(p.numel() for p in m.parameters()) / 1e6, 2), f"latency_ms_{dev.type}": round(lat, 2),
           "minutes": round((time.time() - t0) / 60, 1)}
    C.append_csv_row(C.RESULTS / "classification_runs.csv", row)
    write_table()
    figures(tag, curve, cm)
    print(row)


def write_table():
    with open(C.RESULTS / "classification_runs.csv") as f:
        rows = list(csv.reader(f))
    md = ["# Crop classification benchmark and ablations (test split)", "", "| " + " | ".join(rows[0]) + " |",
          "|" + "---|" * len(rows[0])] + ["| " + " | ".join(r) + " |" for r in rows[1:]]
    C.write_md("06_classification.md", "\n".join(md) + "\n")


def figures(tag, curve, cm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot([c[1] for c in curve], label="train acc"); ax[0].plot([c[3] for c in curve], label="val acc")
    ax[0].set_title(f"{tag}: accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax[1].text(j, i, cm[i, j], ha="center", va="center")
    ax[1].set_xticks(range(3), LABELS); ax[1].set_yticks(range(3), LABELS); ax[1].set_xlabel("predicted"); ax[1].set_ylabel("true")
    ax[1].set_title("test confusion")
    fig.tight_layout()
    fig.savefig(C.FIGS / f"cls_{tag}.png", dpi=110)


if __name__ == "__main__":
    main()
