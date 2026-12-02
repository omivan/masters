"""Overall metrics on the 17 URMP/TRIOS recordings that contain only IRMAS instruments.

1. Recording level: the whole recording is recognised as on IRMAS (3-s windows, hop 1.5 s, S2
   aggregation, threshold 0.35) and the predicted set of instruments is compared with the set that plays.
2. Moment level: 3-s windows (hop --hop, default 0.25 s; --hop 3 gives non-overlapping, independent
   windows, used for the slide) are classified (probability >= 0.35) and compared with the note
   annotation (the instrument counts as playing if it sounds in at least half of the window).
   All 11 classes are scored, so instruments absent from a recording count as false alarms.

Macro averaging over the instruments that occur in these recordings (as the main metric of the thesis),
plus micro averaging for reference; ensemble of the five final models.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import temporal_validation as tv  # noqa: E402
import temporal_validation_urmp as tu  # noqa: E402
from temporal_summary import PURE_URMP  # noqa: E402
from dataset import CLASSES  # noqa: E402

THR, MIN_FRAC = 0.35, 0.5


def pieces():
    for piece in PURE_URMP:
        d = tu.URMP / piece
        mix = tv.load(next(d.glob("AuMix_*.wav")))
        n = int(np.ceil(len(mix) / tv.HOP_LENGTH)) + 1
        gt = {}
        for p in sorted(d.glob("Notes_*.txt")):
            cls = tu.ABBR.get(p.name.split("_")[2])
            if cls:
                gt[cls] = gt.get(cls, np.zeros(n, bool)) | tu.note_activity(p, n)[0]
        yield piece, mix, n, gt
    d = tv.TRIOS / "schubert"
    mix = tv.load(d / "mix.wav")
    n = int(np.ceil(len(mix) / tv.HOP_LENGTH)) + 1
    gt = {}
    for p in sorted(d.glob("*.mid")):
        cls = tv.STEM2CLS.get(p.stem)
        if cls:
            gt[cls] = gt.get(cls, np.zeros(n, bool)) | tv.midi_activity(p, n)
    yield "schubert", mix, n, gt


def prf(tp, fp, fn):
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hop", type=float, default=0.25,
                    help="window hop for the moment level, s; 3 = non-overlapping windows")
    ap.add_argument("--plot", action="store_true", help="save the per-instrument figure to FIG_OUT")
    ap.add_argument("--slides", action="store_true", help="no title (for the slide)")
    args = ap.parse_args()
    hop = tv.WIN if args.hop >= 3 else max(1, int(round(args.hop * tv.FPS)))
    print(f"moment level: hop {hop / tv.FPS:.2f} s")
    mom = {c: np.zeros(3, int) for c in CLASSES}    # tp, fp, fn over windows
    rec = {c: np.zeros(3, int) for c in CLASSES}    # tp, fp, fn over recordings
    present = set()
    for name, mix, n, gt in pieces():
        present |= set(gt)
        p15, _ = tv.window_probs(mix, tv.WIN // 2)
        s = p15.sum(0)
        s = s / s.max()
        p, starts = tv.window_probs(mix, hop)
        for k, c in enumerate(CLASSES):
            g = gt.get(c, np.zeros(n, bool))
            y = np.array([g[st:st + tv.WIN].mean() for st in starts]) >= MIN_FRAC
            yhat = p[:, k] >= THR
            mom[c] += [(yhat & y).sum(), (yhat & ~y).sum(), (~yhat & y).sum()]
            yr, pr = c in gt, s[k] >= THR
            rec[c] += [int(yr and pr), int(pr and not yr), int(yr and not pr)]
        print(f"{name:28s} true {sorted(gt)}  predicted {sorted(c for k, c in enumerate(CLASSES) if s[k] >= THR)}")
    cls = sorted(present)
    print("\n" + "instrument   moment P / R / F1      recording F1")
    for c in cls:
        print(f"{tv.UA[c]:12s} {prf(*mom[c])[0]:.2f} / {prf(*mom[c])[1]:.2f} / {prf(*mom[c])[2]:.2f}      {prf(*rec[c])[2]:.2f}")
    for label, d in (("moment", mom), ("recording", rec)):
        macro = np.mean([prf(*d[c]) for c in cls], 0)
        micro = prf(*np.sum([d[c] for c in CLASSES], 0))
        print(f"{label:9s}  macro P {macro[0]:.3f} R {macro[1]:.3f} F1 {macro[2]:.3f}   "
              f"micro P {micro[0]:.3f} R {micro[1]:.3f} F1 {micro[2]:.3f}")
    if args.plot:
        plot_by_instrument(mom, cls, hop, args.slides)


def plot_by_instrument(mom, cls, hop, slides):
    """Moment-level precision / recall / F1 per instrument, same colours as the per-class IRMAS figure."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    comma = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    m = {c: prf(*mom[c]) for c in cls}
    order = sorted(cls, key=lambda c: m[c][2], reverse=True)
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.27
    for j, (lab, col) in enumerate([("Точність", "#2ca02c"), ("Повнота", "#d62728"), ("F1-міра", "#1f77b4")]):
        vals = [m[c][j] for c in order]
        bars = ax.bar(x + (j - 1) * w, vals, w, label=lab, color=col)
        if j == 2:
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}".replace(".", ","),
                        ha="center", va="bottom", fontsize=9,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=4)
    macro = np.mean([m[c][2] for c in cls])
    ax.axhline(macro, color="k", ls="--", lw=1, label=f"макроусереднена F1 = {macro:.2f}".replace(".", ","))
    ax.set_xticks(x, [tv.UA[c] for c in order])
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(comma)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if not slides:
        ax.set_title("Розпізнавання інструментів у кожен момент часу (URMP, TRIOS)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=10, frameon=False,
              title=f"17 записів, вікна 3 с {'без перекриття' if hop == tv.WIN else 'з кроком 0,25 с'}, поріг 0,35",
              title_fontsize=10)
    fig.tight_layout()
    out = tv.OUT / "moment_by_instrument.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
