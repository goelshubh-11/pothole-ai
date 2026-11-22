"""Train Ultralytics YOLOv8n-seg (detection + instance segmentation) on the prepared dataset.

usage: python training/train_yolo.py --epochs 40 [--model yolov8n-seg.pt] [--imgsz 512] [--no-mosaic] [--name seg]
"""
from __future__ import annotations

import argparse
import shutil
import time

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n-seg.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=C.IMG_SIZE)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="seg")
    ap.add_argument("--no-mosaic", action="store_true", help="augmentation ablation: disable mosaic")
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction of training images (smoke tests)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    C.ensure_dirs()
    from ultralytics import YOLO

    model = YOLO(a.model)
    t0 = time.time()
    model.train(data=str(C.YOLO_DIR / "data.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, seed=a.seed,
                deterministic=True, project=str(C.RUNS / "yolo"), name=a.name, exist_ok=True, patience=15,
                workers=2, mosaic=0.0 if a.no_mosaic else 1.0, fraction=a.fraction, plots=True, verbose=False)
    train_min = (time.time() - t0) / 60
    best = C.RUNS / "yolo" / a.name / "weights" / "best.pt"
    m = YOLO(str(best))
    r = m.val(data=str(C.YOLO_DIR / "data.yaml"), split="test", imgsz=a.imgsz, batch=a.batch,
              project=str(C.RUNS / "yolo"), name=a.name + "_test", exist_ok=True, plots=True, verbose=False)
    row = {"model": f"{a.model} ({a.name})", "epochs": a.epochs, "mosaic": not a.no_mosaic,
           "box_mAP50": round(float(r.box.map50), 4), "box_mAP50_95": round(float(r.box.map), 4),
           "train_minutes": round(train_min, 1)}
    if hasattr(r, "seg") and r.seg is not None:
        row["mask_mAP50"] = round(float(r.seg.map50), 4)
        row["mask_mAP50_95"] = round(float(r.seg.map), 4)
    C.append_csv_row(C.RESULTS / "yolo_runs.csv", row)
    lines = ["# YOLO training runs (Ultralytics validator, test split)", "",
             "| " + " | ".join(row.keys()) + " |", "|" + "---|" * len(row)]
    import csv
    with open(C.RESULTS / "yolo_runs.csv") as f:
        rows = list(csv.DictReader(f))
    lines = lines[:2] + ["| " + " | ".join(rows[0].keys()) + " |", "|" + "---|" * len(rows[0])]
    lines += ["| " + " | ".join(r.values()) + " |" for r in rows]
    C.write_md("03_yolo.md", "\n".join(lines) + "\n")
    for f in ("results.png", "confusion_matrix_normalized.png"):
        src = C.RUNS / "yolo" / a.name / f
        if src.exists():
            shutil.copy(src, C.FIGS / f"yolo_{a.name}_{f}")
    print(row)


if __name__ == "__main__":
    main()
