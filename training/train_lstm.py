"""LSTM road-deterioration forecaster.

Input: 24 months of [condition, rainfall, traffic, sin(month), cos(month)] for one road segment.
Output: the 'do-nothing' condition for the next 6 months. The head predicts non-negative monthly
increments (softplus + cumulative sum) because without repair a road cannot get better.

Training data are simulated with a monsoon-driven deterioration model (common.simulate_segment,
Dehradun rainfall climatology) because no public month-by-month condition records exist for the
city; replace them with municipal inspection logs when available.

usage: python training/train_lstm.py [--epochs 40] [--segments 4000]
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from torch import nn

import common as C

T_IN, H_OUT = 24, 6


class Forecaster(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(5, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.Tanh(), nn.Linear(32, H_OUT))

    def forward(self, x):
        h, _ = self.lstm(x)
        inc = nn.functional.softplus(self.head(h[:, -1])) * 0.05
        return x[:, -1:, 0] + torch.cumsum(inc, dim=1)


def make_data(n, rng):
    X, Y, cls = [], [], []
    for _ in range(n):
        road = rng.choice(list(C.TRAFFIC))
        start = int(rng.integers(0, 12))
        hist, _ = C.simulate_segment(rng, T_IN, road, start)
        # future without repairs, continuing from the last observed state
        last = float(hist[-1, 0])
        fut_feats, fut_c = C.simulate_segment(rng, H_OUT + 1, road, start + T_IN - 1, c0=last, repairs=False)
        X.append(hist)
        Y.append(fut_c[1:])
        cls.append(road)
    return torch.tensor(np.array(X)), torch.tensor(np.array(Y)), cls


def baselines(X, Y):
    last = X[:, -1, 0:1].repeat(1, H_OUT)
    slope = ((X[:, -1, 0] - X[:, -7, 0]) / 6).clamp(min=0)[:, None]
    trend = (X[:, -1, 0:1] + slope * torch.arange(1, H_OUT + 1)[None]).clamp(0, 1)
    return {"persistence": last, "linear trend (6 m)": trend}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--segments", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    C.ensure_dirs()
    C.seed_everything(a.seed)
    rng = np.random.default_rng(a.seed)
    Xtr, Ytr, _ = make_data(a.segments, rng)
    Xva, Yva, _ = make_data(a.segments // 5, rng)
    Xte, Yte, cte = make_data(a.segments // 5, rng)
    m = Forecaster()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    out = C.RUNS / "lstm"
    out.mkdir(parents=True, exist_ok=True)
    best, hist = 1e9, []
    for ep in range(a.epochs):
        m.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 128):
            idx = perm[i:i + 128]
            loss = nn.functional.mse_loss(m(Xtr[idx]), Ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            va = nn.functional.l1_loss(m(Xva), Yva).item()
            tr = nn.functional.l1_loss(m(Xtr[:1000]), Ytr[:1000]).item()
        hist.append((tr, va))
        if va < best:
            best = va
            torch.save(m.state_dict(), out / "best.pt")
    m.load_state_dict(torch.load(out / "best.pt"))
    m.eval()
    with torch.no_grad():
        pred = m(Xte)
    rows = [("LSTM", pred)] + list(baselines(Xte, Yte).items())
    md = ["# LSTM deterioration forecaster (simulated segments, test set)", "",
          f"train/val/test segments: {len(Xtr)}/{len(Xva)}/{len(Xte)}; input 24 months, horizon 6 months; "
          f"params {sum(p.numel() for p in m.parameters())}", "",
          "| model | MAE +1 m | MAE +3 m | MAE +6 m | MAE mean |", "|---|---|---|---|---|"]
    for name, p in rows:
        e = (p - Yte).abs().mean(0)
        md.append(f"| {name} | {e[0]:.4f} | {e[2]:.4f} | {e[5]:.4f} | {e.mean():.4f} |")
    C.write_md("05_lstm.md", "\n".join(md) + "\n")
    print("\n".join(md))
    figures(m, Xte, Yte, pred, hist)


def figures(m, X, Y, pred, hist):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    ax[0].plot([h[0] for h in hist], label="train MAE"); ax[0].plot([h[1] for h in hist], label="val MAE")
    ax[0].set_title("LSTM training"); ax[0].set_xlabel("epoch"); ax[0].legend()
    for k, c in zip(range(3), ["C0", "C1", "C2"]):
        t = np.arange(T_IN)
        ax[1].plot(t, X[k, :, 0], c=c)
        ax[1].plot(np.arange(T_IN, T_IN + H_OUT), Y[k], c=c, ls="--")
        ax[1].plot(np.arange(T_IN, T_IN + H_OUT), pred[k], c=c, marker="o", ms=3)
    ax[1].set_title("history (solid), truth (dashed), LSTM (dots)"); ax[1].set_xlabel("month"); ax[1].set_ylabel("condition index")
    # gate activations for one sequence: sigmoid gates (i,f,o) vs tanh candidate g
    x = X[:1]
    W_ih, W_hh = m.lstm.weight_ih_l0.detach(), m.lstm.weight_hh_l0.detach()
    b = (m.lstm.bias_ih_l0 + m.lstm.bias_hh_l0).detach()
    H = W_hh.shape[1]
    h = torch.zeros(H); c = torch.zeros(H)
    gates = []
    for t in range(x.shape[1]):
        z = W_ih @ x[0, t] + W_hh @ h + b
        i, f, g, o = torch.sigmoid(z[:H]), torch.sigmoid(z[H:2 * H]), torch.tanh(z[2 * H:3 * H]), torch.sigmoid(z[3 * H:])
        c = f * c + i * g
        h = o * torch.tanh(c)
        gates.append(torch.cat([i.mean()[None], f.mean()[None], o.mean()[None], g.mean()[None], x[0, t, 1:2]]))
    gates = torch.stack(gates).numpy()
    for j, name in enumerate(["input gate (sigmoid)", "forget gate (sigmoid)", "output gate (sigmoid)", "candidate g (tanh)", "rainfall"]):
        ax[2].plot(gates[:, j], label=name, ls="--" if name == "rainfall" else "-")
    ax[2].set_title("mean gate activations over the sequence"); ax[2].set_xlabel("month"); ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(C.FIGS / "lstm_forecast_and_gates.png", dpi=120)


if __name__ == "__main__":
    main()
