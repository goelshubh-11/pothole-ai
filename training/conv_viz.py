"""Visual explanations of 2-D and 3-D convolution on road imagery.

1. 2-D: one 3x3 window computed by hand (numbers), hand-designed kernels (Sobel, Laplacian, box blur),
   the learned first-layer filters of the trained RetinaNet ResNet-50 and its layer1 feature maps.
2. 3-D: a dash-cam clip (8 frames simulated by forward motion over a test image, with transient
   rain streaks) convolved with 3x3x3 kernels: a temporal-difference kernel (responds to motion /
   change) and a temporal-average kernel (fades transient noise such as rain, but smears moving structure).

usage: python training/conv_viz.py
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import common as C


def load_test_image():
    items = C.list_split("test")
    best = None
    for ip, lp in items:  # prefer an image with a pothole
        if any(c == 0 for c, _ in C.read_yolo_label(lp)):
            best = ip
            break
    best = best or (items[0][0] if items else None)
    if best is None:
        return Image.fromarray((np.random.rand(256, 256, 3) * 255).astype(np.uint8))
    return Image.open(best).convert("RGB")


def conv2d_figure(img):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = torch.from_numpy(np.asarray(img.convert("L").resize((256, 256)), dtype=np.float32) / 255)[None, None]
    kernels = {
        "Sobel x (vertical edges)": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        "Sobel y (horizontal edges)": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
        "Laplacian (blobs / pothole rims)": [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
        "3x3 box blur": [[1 / 9] * 3] * 3,
    }
    fig, ax = plt.subplots(2, 3, figsize=(14, 9))
    ax[0, 0].imshow(g[0, 0], cmap="gray"); ax[0, 0].set_title("input (grayscale)")
    # one window by hand
    r0, c0 = 128, 128
    win = g[0, 0, r0:r0 + 3, c0:c0 + 3].numpy()
    k = np.array(kernels["Laplacian (blobs / pothole rims)"], dtype=np.float32)
    txt = "window x kernel (Laplacian) at (128,128):\n\n"
    for i in range(3):
        txt += "  ".join(f"{win[i, j]:.2f}*{k[i, j]:+.0f}" for j in range(3)) + "\n"
    txt += f"\nsum = {float((win * k).sum()):+.4f}\n= output pixel (128,128)\n\nout[i,j] = sum_m sum_n x[i+m, j+n] * k[m, n]"
    ax[0, 1].text(0.02, 0.5, txt, family="monospace", fontsize=10, va="center"); ax[0, 1].axis("off")
    for a, (name, kk) in zip([ax[0, 2], ax[1, 0], ax[1, 1], ax[1, 2]], kernels.items()):
        out = F.conv2d(g, torch.tensor(kk, dtype=torch.float32)[None, None], padding=1)
        a.imshow(out[0, 0].abs(), cmap="magma"); a.set_title(name)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(C.FIGS / "conv2d_handmade.png", dpi=110)

    # learned filters of the trained detector backbone
    from torchvision.models import resnet50
    backbone = resnet50(weights=None)
    w = C.RUNS / "torchvision" / "retinanet" / "best.pt"
    src = "random init (train RetinaNet first)"
    if w.exists():
        sd = torch.load(w, map_location="cpu")
        bb = {k.replace("backbone.body.", ""): v for k, v in sd.items() if k.startswith("backbone.body.")}
        backbone.load_state_dict(bb, strict=False)
        src = "trained RetinaNet ResNet-50 backbone"
    backbone.eval()
    fil = backbone.conv1.weight.detach()
    fil = (fil - fil.amin(dim=(1, 2, 3), keepdim=True)) / (fil.amax(dim=(1, 2, 3), keepdim=True) - fil.amin(dim=(1, 2, 3), keepdim=True) + 1e-8)
    x = torch.from_numpy(np.asarray(img.resize((256, 256)), dtype=np.float32) / 255).permute(2, 0, 1)[None]
    x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    with torch.no_grad():
        f = backbone.layer1(backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(x)))))
    fig, ax = plt.subplots(4, 16, figsize=(16, 4.6))
    for i in range(32):
        ax[i // 16, i % 16].imshow(fil[i].permute(1, 2, 0)); ax[i // 16, i % 16].axis("off")
    for i in range(32):
        ax[2 + i // 16, i % 16].imshow(f[0, i], cmap="viridis"); ax[2 + i // 16, i % 16].axis("off")
    fig.suptitle(f"top: 32 of 64 conv1 7x7 filters; bottom: 32 layer1 feature maps ({src})")
    fig.tight_layout(); fig.savefig(C.FIGS / "conv2d_learned.png", dpi=110)


def conv3d_figure(img):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    g = img.convert("L")
    W, H = g.size
    frames = []
    for t in range(8):  # forward motion = progressive zoom towards the bottom of the frame
        s = 1 - 0.04 * t
        box = (W * (1 - s) / 2, H * (1 - s), W * (1 + s) / 2, H)
        f = np.asarray(g.crop(box).resize((128, 128)), dtype=np.float32) / 255
        for _ in range(25):  # transient rain streaks (different every frame)
            x, y = rng.integers(0, 120), rng.integers(0, 110)
            f[y:y + 14, x:x + 1] = 0.95
        frames.append(f)
    clip = torch.tensor(np.stack(frames))[None, None]  # [1,1,T,H,W]
    smooth = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32) / 16
    k_diff = torch.stack([-smooth, torch.zeros(3, 3), smooth])[None, None]       # d/dt
    k_avg = torch.stack([smooth, smooth, smooth])[None, None] / 3                 # temporal mean
    out_diff = F.conv3d(clip, k_diff, padding=(0, 1, 1))[0, 0]
    out_avg = F.conv3d(clip, k_avg, padding=(0, 1, 1))[0, 0]
    fig, ax = plt.subplots(3, 6, figsize=(15, 8))
    for i in range(6):
        ax[0, i].imshow(frames[i + 1], cmap="gray"); ax[0, i].set_title(f"frame {i + 1}")
        ax[1, i].imshow(out_diff[i].abs(), cmap="magma"); ax[1, i].set_title(f"|temporal diff| t={i + 1}")
        ax[2, i].imshow(out_avg[i], cmap="gray"); ax[2, i].set_title(f"temporal mean t={i + 1}")
    for a in ax.flat:
        a.axis("off")
    fig.suptitle("3-D convolution over a dash-cam clip, kernel 3(time)x3x3: input [1,1,8,128,128] -> output [1,1,6,128,128]\n"
                 "difference kernel highlights change (camera motion, rain); mean kernel fades transient rain streaks but also "
                 "smears moving structure -> video models need motion compensation (or per-frame 2-D detection + tracking)")
    fig.tight_layout(); fig.savefig(C.FIGS / "conv3d_video.png", dpi=110)


def main():
    C.ensure_dirs()
    img = load_test_image()
    conv2d_figure(img)
    conv3d_figure(img)
    print("wrote", C.FIGS / "conv2d_handmade.png", C.FIGS / "conv2d_learned.png", C.FIGS / "conv3d_video.png")


if __name__ == "__main__":
    main()
