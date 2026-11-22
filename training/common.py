"""Shared helpers for the training side (Python is used for training only;
the deployed application is the Java program in src/main/java)."""
from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
YOLO_DIR = PROCESSED / "yolo"
MODELS = ROOT / "models"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
CLASS_NAMES = ["pothole", "crack"]
IMG_SIZE = 512


def ensure_dirs():
    for d in (PROCESSED, MODELS, RUNS, RESULTS, FIGS):
        d.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------- labels

def read_yolo_label(path: Path):
    """Returns list of (cls, polygon Nx2 normalised). Plain box rows become 4-point polygons."""
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        t = line.split()
        if len(t) < 5:
            continue
        c = int(t[0])
        v = np.array([float(x) for x in t[1:]], dtype=np.float64)
        if len(v) == 4:
            cx, cy, w, h = v
            poly = np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                             [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]])
        else:
            poly = v[: len(v) // 2 * 2].reshape(-1, 2)
        out.append((c, np.clip(poly, 0, 1)))
    return out


def polygon_area(poly: np.ndarray) -> float:
    """Shoelace formula; with normalised coords this is the fraction of the image."""
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def poly_box(poly: np.ndarray):
    return float(poly[:, 0].min()), float(poly[:, 1].min()), float(poly[:, 0].max()), float(poly[:, 1].max())


def list_split(split: str):
    """(image_path, label_path) pairs of the prepared YOLO dataset."""
    imgs = sorted((YOLO_DIR / "images" / split).glob("*"))
    return [(p, YOLO_DIR / "labels" / split / (p.stem + ".txt")) for p in imgs
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")]


# --------------------------------------------------------------------------- letterbox (identical to Java Letterbox)

def letterbox(img, size: int = IMG_SIZE):
    """PIL image -> (PIL size x size, scale, padx, pady); grey 114 padding, centred."""
    from PIL import Image
    w, h = img.size
    s = min(size / w, size / h)
    nw, nh = round(w * s), round(h * s)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(img.convert("RGB").resize((nw, nh), Image.BILINEAR), (px, py))
    return canvas, s, px, py


# --------------------------------------------------------------------------- metrics (same definitions as Java Metrics)

def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def average_precision(preds, gts, cls, thr=0.5):
    """preds/gts: list per image of lists (box, score, cls) / (box, cls). VOC all-point AP."""
    scored, n_gt = [], 0
    for p_img, g_img in zip(preds, gts):
        g = [b for b, c in g_img if c == cls]
        n_gt += len(g)
        used = [False] * len(g)
        for box, s, c in sorted([p for p in p_img if p[2] == cls], key=lambda t: -t[1]):
            best, bi = -1, thr
            for j, gb in enumerate(g):
                if not used[j]:
                    v = iou(box, gb)
                    if v >= bi:
                        best, bi = j, v
            if best >= 0:
                used[best] = True
            scored.append((s, best >= 0))
    if n_gt == 0:
        return float("nan")
    scored.sort(key=lambda t: -t[0])
    tp = np.cumsum([1 if t else 0 for _, t in scored]) if scored else np.array([])
    prec = tp / (np.arange(len(scored)) + 1) if scored else np.array([])
    rec = tp / n_gt if scored else np.array([])
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    return float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))


def mean_ap(preds, gts, classes=(0, 1), thr=0.5):
    aps = [average_precision(preds, gts, c, thr) for c in classes]
    aps = [a for a in aps if not math.isnan(a)]
    return float(np.mean(aps)) if aps else float("nan")


# --------------------------------------------------------------------------- road deterioration simulator
# Monthly normal rainfall for Dehradun (mm, approximate climatology) -> monsoon-driven damage.
DEHRADUN_RAIN_MM = [47, 55, 52, 21, 47, 230, 630, 620, 290, 40, 8, 22]
TRAFFIC = {"arterial": 0.9, "collector": 0.6, "local": 0.3}


def simulate_segment(rng: np.random.Generator, months: int, road_class: str, start_month: int = 0,
                     c0: float | None = None, repairs: bool = True):
    """Returns (features [months, 5], condition [months]) for one road segment.
    features = condition, rainfall (0..1), traffic (0..1), sin(month), cos(month)."""
    c = rng.uniform(0.02, 0.35) if c0 is None else c0
    base_traffic = TRAFFIC[road_class]
    feats, cond = [], []
    for t in range(months):
        m = (start_month + t) % 12
        rain = max(0.0, DEHRADUN_RAIN_MM[m] / 650 * rng.lognormal(0, 0.25))
        traffic = float(np.clip(base_traffic + rng.normal(0, 0.05), 0, 1))
        feats.append([c, min(rain, 1.5), traffic, math.sin(2 * math.pi * m / 12), math.cos(2 * math.pi * m / 12)])
        cond.append(c)
        dc = 0.003 + 0.035 * rain * (0.4 + traffic) * (0.25 + c) + 0.008 * traffic * c + rng.normal(0, 0.003)
        c = float(np.clip(c + max(0.0, dc), 0, 1))
        if repairs and c > 0.7 and rng.random() < 0.25:
            c = float(rng.uniform(0.0, 0.12))  # patching / resurfacing
    return np.array(feats, dtype=np.float32), np.array(cond, dtype=np.float32)


def write_md(name: str, text: str):
    ensure_dirs()
    (RESULTS / name).write_text(text)


def append_csv_row(path: Path, row: dict):
    import csv
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))
