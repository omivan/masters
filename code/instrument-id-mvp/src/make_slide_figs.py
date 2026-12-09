"""
Illustrations for the ПМК-2026 slides (Ukrainian labels):

  pmk_00_vid_zvuku_do_mel.png   — waveform → STFT spectrogram → log-mel spectrogram
  pmk_00b_typy_filtriv.png      — the three first-layer filter shapes drawn on a log-mel spectrogram
  pmk_00c_mel_vs_log.png        — why a fixed-height timbre filter is inconsistent on the mel axis
                                  but not on a log axis

Usage:
    python src/make_slide_figs.py [--clip <wav>]
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from matplotlib import patheffects
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).parent))
from features import HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE, TIME_FRAMES, _mel_transform  # noqa: E402

ROOT = Path(__file__).parent.parent
TRAIN = ROOT / "data" / "IRMAS" / "training" / "IRMAS-TrainingData"
OUT = Path(os.environ["FIG_OUT"]) if os.environ.get("FIG_OUT") else ROOT.parent.parent / "thesis" / "Presentation" / "Images" / "pmk"
DEFAULT_CLIP = TRAIN / "flu" / "008__[flu][nod][cla]0393__1.wav"

plt.rcParams.update({"font.family": os.environ.get("FIG_FONT", "Arial"), "font.size": 11, "axes.titlesize": 12,
                     "axes.formatter.use_mathtext": False})
comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))

# mel grid exactly as torchaudio builds it (HTK formula, f_min 0, f_max sr/2)
hz_to_mel = lambda f: 2595.0 * np.log10(1.0 + np.asarray(f, dtype=float) / 700.0)
MEL_STEP = hz_to_mel(SAMPLE_RATE / 2) / (N_MELS + 1)
mel_bin = lambda f: hz_to_mel(f) / MEL_STEP - 1.0               # fractional mel-bin index
F_MIN, BPO = 32.70, 24
log_bin = lambda f: BPO * np.log2(np.asarray(f, dtype=float) / F_MIN)


def load(path):
    data, sr = sf.read(path, always_2d=True)
    x = torch.from_numpy(data.mean(1)).float()
    if sr != SAMPLE_RATE:
        import torchaudio.functional as AF
        x = AF.resample(x, sr, SAMPLE_RATE)
    x = x / x.abs().max()
    return x


def mel_ticks(ax, freqs=(100, 250, 500, 1000, 2000, 4000, 8000)):
    ax.set_yticks([mel_bin(f) for f in freqs])
    ax.set_yticklabels([f"{f / 1000:g} кГц".replace(".", ",") if f >= 1000 else f"{f} Гц" for f in freqs])


def fig_pipeline(x, stem):
    t = np.arange(len(x)) / SAMPLE_RATE
    spec = torch.stft(x, N_FFT, HOP_LENGTH, window=torch.hann_window(N_FFT), return_complex=True).abs()
    spec_db = 20 * np.log10(spec.numpy() / spec.max().item() + 1e-6)
    logmel = torch.log(_mel_transform(x.unsqueeze(0))[0] + 1e-9).numpy()[:, :TIME_FRAMES]
    dur = TIME_FRAMES * HOP_LENGTH / SAMPLE_RATE

    fig, all_axs = plt.subplots(1, 5, figsize=(15, 4.0),
                                gridspec_kw=dict(width_ratios=[1, 0.32, 1, 0.42, 1], wspace=0.02))
    axs = all_axs[[0, 2, 4]]
    for k, (x0, x1) in ((1, (0.05, 0.42)), (3, (0.25, 0.62))):            # arrow columns
        a = all_axs[k]; a.axis("off"); a.set_xlim(0, 1); a.set_ylim(0, 1)
        a.annotate("", xy=(x1, 0.5), xytext=(x0, 0.5),
                   arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#444", mutation_scale=24))
    ax = axs[0]
    ax.plot(t, x.numpy(), lw=0.4, color="#1f4e79")
    ax.set_xlim(0, dur); ax.set_ylim(-1.05, 1.05)
    ax.set_title("1. Звуковий сигнал"); ax.set_xlabel("Час, с"); ax.set_ylabel("Амплітуда")
    ax.xaxis.set_major_formatter(comma); ax.yaxis.set_major_formatter(comma)

    ax = axs[1]
    fr = np.fft.rfftfreq(N_FFT, 1 / SAMPLE_RATE)
    im = ax.imshow(spec_db[:, :TIME_FRAMES], origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0,
                   extent=[0, dur, 0, fr[-1] / 1000])
    ax.set_title("2. Спектрограма (перетворення Фур'є)"); ax.set_xlabel("Час, с"); ax.set_ylabel("Частота, кГц")
    ax.xaxis.set_major_formatter(comma)
    cb1 = fig.colorbar(im, ax=ax, pad=0.02); cb1.set_label("дБ")

    ax = axs[2]
    im = ax.imshow(logmel, origin="lower", aspect="auto", cmap="magma", extent=[0, dur, -0.5, N_MELS - 0.5],
                   vmin=logmel.max() - 18, vmax=logmel.max())
    ax.set_title("3. Мел-спектрограма (128 смуг)"); ax.set_xlabel("Час, с"); mel_ticks(ax)
    ax.xaxis.set_major_formatter(comma)
    cb2 = fig.colorbar(im, ax=ax, pad=0.02); cb2.set_label("логарифм потужності")

    fig.savefig(OUT / "pmk_00_vid_zvuku_do_mel.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return logmel, dur


def fig_filters(logmel, dur):
    sec = dur / TIME_FRAMES                                         # seconds per frame
    fig, ax = plt.subplots(figsize=(10, 3.9))
    ax.imshow(logmel, origin="lower", aspect="auto", cmap="gray_r", extent=[0, dur, -0.5, N_MELS - 0.5],
              vmin=logmel.max() - 18, vmax=logmel.max())
    mel_ticks(ax); ax.set_xlabel("Час, с"); ax.xaxis.set_major_formatter(comma)
    ax.set_title("Форми фільтрів першого шару на мел-спектрограмі")
    shapes = [  # (t0 frames, bin0, width frames, height bins, colour, label)
        (20, 40, 3, 3, "#2ca02c", "квадратний 3×3: локальні деталі"),
        (55, 10, 1, 49, "#d62728", "тембральний 49×1: форма спектра в одному кадрі"),
        (80, 75, 31, 1, "#1f77b4", "часовий 1×31 (0,7 с): зміна в часі"),
    ]
    for t0, b0, w, h, c, lab in shapes:
        ax.add_patch(Rectangle((t0 * sec, b0 - 0.5), w * sec, h, fill=True, alpha=0.35, color=c, lw=0))
        ax.add_patch(Rectangle((t0 * sec, b0 - 0.5), w * sec, h, fill=False, ec=c, lw=2.2, label=lab))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=11, frameon=False,
              handlelength=1.5, columnspacing=1.2)
    fig.savefig(OUT / "pmk_00b_typy_filtriv.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_mel_vs_log():
    """A scale: one timbre (harmonics 1/h up to Nyquist) played as A3, A4, A5, A6. Shown as the model
    sees it: log-mel spectrogram and the same spectrogram resampled to the log axis with the model's
    own interpolation matrix. A 49-band timbre filter is drawn from each fundamental."""
    from model import LogFreqPonsConv
    to_log = LogFreqPonsConv(1, 32).to_log.numpy()                     # [L, 128]
    notes = [220.0, 440.0, 880.0, 1760.0]
    seg = 0.75                                                           # seconds per note
    t = torch.arange(int(seg * SAMPLE_RATE)) / SAMPLE_RATE
    env = torch.clamp(t / 0.02, max=1) * torch.clamp((seg - t) / 0.05, max=1)
    parts = []
    for f0 in notes:
        hs = [h for h in range(1, 9) if f0 * h < SAMPLE_RATE / 2 * 0.95]
        parts.append(env * sum(torch.sin(2 * np.pi * f0 * h * t) / h for h in hs))
    x = torch.cat(parts); x = x / x.abs().max()
    mel = _mel_transform(x.unsqueeze(0))[0].numpy()                      # [128, T] power
    lg = np.clip(to_log @ mel, 1e-12, None)                              # [L, T]
    db = lambda p: 10 * np.log10(p / p.max() + 1e-9)
    n_t = mel.shape[1]; dur = len(x) / SAMPLE_RATE
    K = 49

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(wspace=0.22))
    for ax, S, fn, ttl in ((axs[0], db(mel), mel_bin, "Мел-вісь (128 смуг)"),
                           (axs[1], db(lg), log_bin, "Логарифмічна вісь (24 смуги на октаву)")):
        ax.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=-50, vmax=0,
                  extent=[0, dur, -0.5, S.shape[0] - 0.5])
        for i, f0 in enumerate(notes):
            x0, x1 = i * seg + 0.06, (i + 1) * seg - 0.06
            lo = fn(f0)
            ax.add_patch(Rectangle((x0, lo - 0.5), x1 - x0, K, fill=False, ec="#4fc3f7", lw=2.2, ls="-"))
            harm = fn(f0 * np.arange(1, 9))
            harm = harm[(f0 * np.arange(1, 9)) < SAMPLE_RATE / 2 * 0.95]
            n_in = int(np.sum(harm <= lo + K - 1))
            word = "обертони" if n_in in (2, 3, 4) else "обертонів"
            ax.text((x0 + x1) / 2, min(lo + K + 2, S.shape[0] * 0.97), f"{n_in} {word}", ha="center",
                    va="bottom", fontsize=10.5, color="white", fontweight="bold",
                    path_effects=[patheffects.withStroke(linewidth=3, foreground="black")])
        ax.set_xticks([(i + 0.5) * seg for i in range(len(notes))])
        ax.set_xticklabels([f"{f0:g} Гц".replace(".", ",") for f0 in notes])
        ax.set_xlabel("Нота (основний тон)")
        ax.set_ylabel("Номер смуги"); ax.set_title(ttl)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color="#4fc3f7", lw=2.2)],
               ["тембральний фільтр висотою 49 смуг, поставлений на основний тон; підпис — скільки обертонів у ньому"],
               loc="lower center", bbox_to_anchor=(0.5, -0.06), fontsize=11, frameon=False)
    fig.savefig(OUT / "pmk_00c_mel_vs_log.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default=str(DEFAULT_CLIP))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    x = load(args.clip)
    logmel, dur = fig_pipeline(x, Path(args.clip).stem)
    fig_filters(logmel, dur)
    fig_mel_vs_log()
    print("saved to", OUT)


if __name__ == "__main__":
    main()
