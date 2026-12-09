"""Figure: model input of one training clip - log-mel spectrogram and its first and second time derivatives.

The derivatives are computed exactly as in the model (central difference along time, edges replicated).
Usage: FIG_FONT="Times New Roman" FIG_OUT=<dir> python src/plot_deltas.py
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).parent))
from features import HOP_LENGTH, SAMPLE_RATE, compute_mel_spectrogram  # noqa: E402

ROOT = Path(__file__).parent.parent
CLIP = ROOT / "data" / "IRMAS" / "training" / "IRMAS-TrainingData" / "flu" / "008__[flu][nod][cla]0393__1.wav"
OUT = Path(os.environ.get("FIG_OUT", ROOT / "plots" / "final"))
plt.rcParams["font.family"] = os.environ.get("FIG_FONT", "Times New Roman")
plt.rcParams["mathtext.fontset"] = "stix"          # Times-like math, matches the thesis text


def delta(x):
    """Same as the model: (x[t+1] - x[t-1]) / 2 with replicated edges, x: [F, T]."""
    t = torch.from_numpy(x)[None, None]
    tp = F.pad(t, (1, 1, 0, 0), mode="replicate")
    return ((tp[..., 2:] - tp[..., :-2]) * 0.5)[0, 0].numpy()


def main():
    m = compute_mel_spectrogram(CLIP, use_cache=False)
    d1 = delta(m)
    d2 = delta(d1)
    extent = [0, m.shape[1] * HOP_LENGTH / SAMPLE_RATE, 0, m.shape[0]]
    comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    panels = [(m, "Логарифмічна мел-спектрограма $M$", "magma", None),
              (d1, "Перша похідна $\\Delta M$", "RdBu_r", np.percentile(np.abs(d1), 99)),
              (d2, "Друга похідна $\\Delta^2 M$", "RdBu_r", np.percentile(np.abs(d2), 99))]
    for ax, (img, title, cmap, lim) in zip(axes, panels):
        kw = dict(vmin=-lim, vmax=lim) if lim else dict(vmin=np.percentile(img, 2), vmax=img.max())
        im = ax.imshow(img, origin="lower", aspect="auto", cmap=cmap, extent=extent, **kw)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Час, с")
        ax.xaxis.set_major_formatter(comma)
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, format=comma)
    axes[0].set_ylabel("Номер мел-смуги")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "deltas_thesis.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
