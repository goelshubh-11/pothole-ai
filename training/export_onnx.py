"""Export trained models to ONNX for the Java application and verify them with ONNX Runtime.

  models/retinanet_r50_fpn.onnx   images[1,3,512,512] -> boxes[N,4], scores[N], labels[N]
  models/fasterrcnn_r50_fpn.onnx  same interface
  models/yolov8n_seg.onnx         images[1,3,512,512] -> output0[1,4+2+32,N], output1[1,32,128,128]
  models/lstm_deterioration.onnx  seq[1,T,5] -> forecast[1,6]

usage: python training/export_onnx.py [--only retinanet,fasterrcnn,yolo,lstm]
"""
from __future__ import annotations

import argparse
import shutil

import numpy as np
import torch

import common as C


class TvWrap(torch.nn.Module):
    """Batch-of-one tensor interface around a torchvision detector (pre/post-processing + NMS inside)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        o = self.m([x[0]])[0]
        return o["boxes"], o["scores"], o["labels"]


def onnx_export(model, dummy, path, inputs, outputs, dynamic):
    kw = dict(opset_version=17, input_names=inputs, output_names=outputs, dynamic_axes=dynamic, do_constant_folding=True)
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kw)
    except TypeError:  # older torch without the dynamo flag
        torch.onnx.export(model, dummy, str(path), **kw)


def sample_input():
    from PIL import Image
    items = C.list_split("test")
    if items:
        canvas, *_ = C.letterbox(Image.open(items[0][0]))
        return torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255).permute(2, 0, 1)[None]
    return torch.rand(1, 3, C.IMG_SIZE, C.IMG_SIZE)


def export_torchvision(arch):
    from train_torchvision import build
    w = C.RUNS / "torchvision" / arch / "best.pt"
    if not w.exists():
        print(f"skip {arch}: {w} missing")
        return
    m = build(arch, pretrained=False)
    m.load_state_dict(torch.load(w, map_location="cpu"))
    if arch == "retinanet":
        m.score_thresh = 0.05
        m.detections_per_img = 100
    else:
        m.roi_heads.score_thresh = 0.05
        m.roi_heads.detections_per_img = 100
    m.eval()
    x = sample_input()
    path = C.MODELS / f"{arch}_r50_fpn.onnx"
    wrap = TvWrap(m).eval()
    onnx_export(wrap, (x,), path, ["images"], ["boxes", "scores", "labels"],
                {"boxes": {0: "n"}, "scores": {0: "n"}, "labels": {0: "n"}})
    with torch.no_grad():
        ref = wrap(x)
    verify(path, x, ref)


def export_yolo(name="seg"):
    from ultralytics import YOLO
    w = C.RUNS / "yolo" / name / "weights" / "best.pt"
    if not w.exists():
        print(f"skip yolo: {w} missing")
        return
    f = YOLO(str(w)).export(format="onnx", imgsz=C.IMG_SIZE, opset=17, dynamic=False, simplify=False)
    dst = C.MODELS / "yolov8n_seg.onnx"
    shutil.copy(f, dst)
    import onnxruntime as ort
    s = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    outs = s.run(None, {s.get_inputs()[0].name: sample_input().numpy()})
    print(f"{dst.name}: outputs {[o.shape for o in outs]} (expect [1,4+nc+32,N] and [1,32,128,128])")


def export_lstm():
    from train_lstm import Forecaster
    w = C.RUNS / "lstm" / "best.pt"
    if not w.exists():
        print(f"skip lstm: {w} missing")
        return
    m = Forecaster()
    m.load_state_dict(torch.load(w, map_location="cpu"))
    m.eval()
    x = torch.rand(1, 24, 5)
    path = C.MODELS / "lstm_deterioration.onnx"
    onnx_export(m, (x,), path, ["seq"], ["forecast"], {"seq": {1: "T"}})
    with torch.no_grad():
        verify(path, x, (m(x),))


def verify(path, x, ref):
    import onnxruntime as ort
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    outs = s.run(None, {s.get_inputs()[0].name: x.numpy()})
    diffs = []
    for o, r in zip(outs, ref):
        r = r.numpy()
        if o.shape == r.shape and o.size:
            diffs.append(float(np.abs(o.astype(np.float64) - r.astype(np.float64)).max()))
    print(f"{path.name}: {[o.shape for o in outs]}  max |onnx - torch| = {max(diffs) if diffs else 'n/a'}  "
          f"size {path.stat().st_size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="retinanet,fasterrcnn,yolo,lstm")
    a = ap.parse_args()
    C.ensure_dirs()
    todo = a.only.split(",")
    if "retinanet" in todo:
        export_torchvision("retinanet")
    if "fasterrcnn" in todo:
        export_torchvision("fasterrcnn")
    if "yolo" in todo:
        export_yolo()
    if "lstm" in todo:
        export_lstm()


if __name__ == "__main__":
    main()
