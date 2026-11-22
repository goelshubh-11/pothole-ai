"""Generative augmentation: convolutional VAE and class-conditional DCGAN on 64x64 road crops.

* VAE (latent 16): reconstruction + KL; the latent space is visualised (PCA of encodings coloured by
  class, and a decoded 2-D traversal). Class-conditional samples are drawn from a Gaussian fitted to
  each class's encodings.
* cGAN (DCGAN + label embedding): generates labelled intact / pothole / crack crops.
Both write synthetic crops to data/processed/synthetic/{vae,gan}/<class>/ for the augmentation
experiment in train_classifier.py (--synthetic vae|gan).

usage: python training/train_generative.py [--epochs-vae 40] [--epochs-gan 60] [--per-class 300]
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

import common as C
from train_classifier import CROPS, LABELS, SYN, build_crops, list_crops

S = 64
NZ_VAE, NZ_GAN = 16, 64


class Crops(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        x = torch.from_numpy(np.asarray(Image.open(p).convert("RGB").resize((S, S)), dtype=np.float32) / 255).permute(2, 0, 1)
        if torch.rand(1) < 0.5:
            x = x.flip(-1)
        return x, y


def enc_block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.LeakyReLU(0.2))


def dec_block(i, o):
    return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU())


class VAE(nn.Module):
    def __init__(self, nz=NZ_VAE):
        super().__init__()
        self.enc = nn.Sequential(enc_block(3, 32), enc_block(32, 64), enc_block(64, 128), enc_block(128, 256), nn.Flatten())
        self.mu, self.logvar = nn.Linear(256 * 16, nz), nn.Linear(256 * 16, nz)
        self.fc = nn.Linear(nz, 256 * 16)
        self.dec = nn.Sequential(dec_block(256, 128), dec_block(128, 64), dec_block(64, 32), nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h).clamp(-8, 8)

    def decode(self, z):
        return self.dec(self.fc(z).view(-1, 256, 4, 4))

    def forward(self, x):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)  # reparameterisation trick
        return self.decode(z), mu, lv


class G(nn.Module):
    def __init__(self, nz=NZ_GAN, ncls=3):
        super().__init__()
        self.emb = nn.Embedding(ncls, 16)
        self.net = nn.Sequential(nn.ConvTranspose2d(nz + 16, 256, 4, 1, 0), nn.BatchNorm2d(256), nn.ReLU(),
                                 dec_block(256, 128), dec_block(128, 64), dec_block(64, 32),
                                 nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Tanh())

    def forward(self, z, y):
        return self.net(torch.cat([z, self.emb(y)], 1)[:, :, None, None])


class D(nn.Module):
    def __init__(self, ncls=3):
        super().__init__()
        self.emb = nn.Embedding(ncls, S * S)
        self.net = nn.Sequential(nn.Conv2d(4, 64, 4, 2, 1), nn.LeakyReLU(0.2), enc_block(64, 128), enc_block(128, 256),
                                 enc_block(256, 512), nn.Conv2d(512, 1, 4, 1, 0), nn.Flatten())

    def forward(self, x, y):
        return self.net(torch.cat([x, self.emb(y).view(-1, 1, S, S)], 1))


def train_vae(loader, epochs, dev, beta=1.0):
    m = VAE().to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    hist = []
    for ep in range(epochs):
        rec_t = kl_t = n = 0
        for x, _ in loader:
            x = x.to(dev)
            r, mu, lv = m(x)
            rec = nn.functional.mse_loss(r, x, reduction="sum") / len(x)
            kl = -0.5 * torch.sum(1 + lv - mu ** 2 - lv.exp()) / len(x)
            loss = rec + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            rec_t += rec.item() * len(x); kl_t += kl.item() * len(x); n += len(x)
        hist.append((rec_t / n, kl_t / n))
        print(f"VAE epoch {ep + 1}: recon {rec_t / n:.1f} KL {kl_t / n:.2f}", flush=True)
    return m, hist


def train_gan(loader, epochs, dev):
    g, d = G().to(dev), D().to(dev)
    og = torch.optim.Adam(g.parameters(), lr=2e-4, betas=(0.5, 0.999))
    od = torch.optim.Adam(d.parameters(), lr=2e-4, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    hist = []
    for ep in range(epochs):
        ld = lg = n = 0
        for x, y in loader:
            x, y = x.to(dev) * 2 - 1, y.to(dev)
            z = torch.randn(len(x), NZ_GAN, device=dev)
            fake = g(z, y)
            real_t = torch.full((len(x), 1), 0.9, device=dev)  # one-sided label smoothing
            loss_d = bce(d(x, y), real_t) + bce(d(fake.detach(), y), torch.zeros(len(x), 1, device=dev))
            od.zero_grad(); loss_d.backward(); od.step()
            loss_g = bce(d(fake, y), torch.ones(len(x), 1, device=dev))
            og.zero_grad(); loss_g.backward(); og.step()
            ld += loss_d.item() * len(x); lg += loss_g.item() * len(x); n += len(x)
        hist.append((ld / n, lg / n))
        print(f"GAN epoch {ep + 1}: D {ld / n:.3f} G {lg / n:.3f}", flush=True)
    return g, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs-vae", type=int, default=40)
    ap.add_argument("--epochs-gan", type=int, default=60)
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    C.ensure_dirs()
    C.seed_everything(a.seed)
    build_crops()
    dev = C.device()
    items = list_crops(CROPS / "train")
    loader = DataLoader(Crops(items), batch_size=64, shuffle=True, num_workers=2, drop_last=True)
    vae, vh = train_vae(loader, a.epochs_vae, dev)
    gen, gh = train_gan(loader, a.epochs_gan, dev)
    out = C.RUNS / "generative"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(vae.state_dict(), out / "vae.pt")
    torch.save(gen.state_dict(), out / "gan_g.pt")

    # ---- latent space of the VAE
    vae.eval()
    mus, ys = [], []
    with torch.no_grad():
        for x, y in DataLoader(Crops(items), batch_size=128):
            mus.append(vae.encode(x.to(dev))[0].cpu()); ys.append(y)
    mus, ys = torch.cat(mus).numpy(), torch.cat(ys).numpy()
    mean = mus.mean(0)
    U, Sv, Vt = np.linalg.svd(mus - mean, full_matrices=False)  # PCA via SVD
    pcs = (mus - mean) @ Vt[:2].T

    # ---- synthetic data
    rng = np.random.default_rng(a.seed)
    gen.eval()
    with torch.no_grad():
        for c, lab in enumerate(LABELS):
            zc = mus[ys == c]
            if len(zc) < 2:
                continue
            cov = np.cov(zc.T) + 1e-4 * np.eye(zc.shape[1])
            z = torch.tensor(rng.multivariate_normal(zc.mean(0), cov, a.per_class), dtype=torch.float32, device=dev)
            write_images(vae.decode(z).cpu(), SYN / "vae" / lab)
            imgs = (gen(torch.randn(a.per_class, NZ_GAN, device=dev), torch.full((a.per_class,), c, device=dev)).cpu() + 1) / 2
            write_images(imgs, SYN / "gan" / lab)
    figures(vae, gen, items, pcs, ys, vh, gh, Vt, mean, dev)
    md = ["# Generative models (VAE / cGAN)", "", f"training crops: {len(items)} ({', '.join(f'{l}={int((ys == i).sum())}' for i, l in enumerate(LABELS))})",
          f"VAE final recon MSE/img {vh[-1][0]:.1f}, KL {vh[-1][1]:.2f}; cGAN final D loss {gh[-1][0]:.3f}, G loss {gh[-1][1]:.3f}",
          f"PCA of VAE latent means: first two components explain {100 * (Sv[:2] ** 2).sum() / (Sv ** 2).sum():.1f}% of latent variance",
          f"synthetic crops written: {a.per_class} per class per model -> data/processed/synthetic/{{vae,gan}}/",
          "", "Use in the classifier ablation: train_classifier.py --train-frac 0.1 --synthetic vae|gan"]
    C.write_md("07_generative.md", "\n".join(md) + "\n")
    print("\n".join(md))


def write_images(t, d):
    d.mkdir(parents=True, exist_ok=True)
    for i, x in enumerate(t):
        Image.fromarray((x.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)).resize((96, 96), Image.BILINEAR).save(d / f"syn_{i:04d}.png")


def figures(vae, gen, items, pcs, ys, vh, gh, Vt, mean, dev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for c, lab in enumerate(LABELS):
        ax[0].scatter(pcs[ys == c, 0], pcs[ys == c, 1], s=6, alpha=0.6, label=lab)
    ax[0].set_title("VAE latent space (PCA of encodings)"); ax[0].legend()
    ax[1].plot([h[0] for h in vh]); ax[1].set_title("VAE reconstruction loss"); ax[1].set_xlabel("epoch")
    ax[2].plot([h[0] for h in gh], label="D"); ax[2].plot([h[1] for h in gh], label="G"); ax[2].set_title("cGAN losses"); ax[2].legend()
    fig.tight_layout(); fig.savefig(C.FIGS / "vae_latent_and_losses.png", dpi=120)
    # traversal of the 2 principal latent directions
    with torch.no_grad():
        grid = []
        for yv in np.linspace(-2.5, 2.5, 8):
            for xv in np.linspace(-2.5, 2.5, 8):
                grid.append(mean + xv * pcs[:, 0].std() * Vt[0] + yv * pcs[:, 1].std() * Vt[1])
        dec = vae.decode(torch.tensor(np.array(grid), dtype=torch.float32, device=dev)).cpu()
        tile(dec, 8, C.FIGS / "vae_latent_traversal.png")
        real = torch.stack([Crops(items)[i][0] for i in np.linspace(0, len(items) - 1, 16).astype(int)])
        rec = vae(real.to(dev))[0].cpu()
        tile(torch.cat([real, rec]), 16, C.FIGS / "vae_reconstructions.png")
        z = torch.randn(24, NZ_GAN, device=dev)
        y = torch.arange(3, device=dev).repeat_interleave(8)
        tile((gen(z, y).cpu() + 1) / 2, 8, C.FIGS / "gan_samples_by_class.png")


def tile(t, cols, path):
    rows = (len(t) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * S, rows * S), "white")
    for i, x in enumerate(t):
        canvas.paste(Image.fromarray((x.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)), ((i % cols) * S, (i // cols) * S))
    canvas.save(path)


if __name__ == "__main__":
    main()
