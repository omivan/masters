"""
Temporal validation: does the model find WHEN each instrument plays?

Ground truth comes from the TRIOS dataset (Fritsch & Plumbley, 2013; zenodo.org/record/6797837):
chamber-music trios recorded instrument by instrument, with a score-aligned MIDI file per
instrument. An instrument is "active" at time t if at least one of its MIDI notes sounds at t.
As a cross-check, activity is also derived from the energy of the isolated stem.

The model (ensemble of the 5 final runs) is applied to the mixture with a 3-s window and a
fine hop (0.25 s). Every window gets a ground-truth label from the fraction of the window in
which the instrument is active, and the window probability is compared with it:
  * ROC AUC per instrument (threshold-free),
  * window precision / recall / F1 at a fixed probability threshold,
  * onset / offset timing: every ground-truth boundary (entry or exit of an instrument, rests
    shorter than MIN_GAP ignored) is matched to the nearest predicted boundary of the same type;
    we report the absolute error and the share of boundaries found within +-1 s and +-1.5 s,
  * false alarms of the 8 instruments that do not play in the piece.

Usage:
    python src/temporal_validation.py                  # Schubert trio (violin, cello, piano)
    python src/temporal_validation.py --piece mozart   # other TRIOS pieces
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pretty_midi
import soundfile as sf
import torch
import torchaudio.functional as AF
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from dataset import CLASSES  # noqa: E402
from evaluate_test_sliding import MODEL_MAP  # noqa: E402
from features import HOP_LENGTH, SAMPLE_RATE, _mel_transform  # noqa: E402

ROOT = Path(__file__).parent.parent
TRIOS = ROOT / "data" / "TRIOS" / "TRIOS Dataset"
OUT = Path(os.environ["FIG_OUT"]) if os.environ.get("FIG_OUT") else ROOT / "plots" / "temporal"
plt.rcParams["font.family"] = os.environ.get("FIG_FONT", plt.rcParams["font.family"])
CKPT = [ROOT / "checkpoints" / f"Abl_AvgPool_6705_all_seed{s}.pt" for s in range(5)]
STEM2CLS = {"violin": "vio", "cello": "cel", "piano": "pia", "clarinet": "cla",
            "trumpet": "tru", "saxophone": "sax"}      # horn, viola, bassoon, drums: not in IRMAS
UA = {"cel": "Віолончель", "cla": "Кларнет", "flu": "Флейта", "gac": "Акуст. гітара",
      "gel": "Електрогітара", "org": "Орган", "pia": "Фортепіано", "sax": "Саксофон",
      "tru": "Труба", "vio": "Скрипка", "voi": "Голос"}
WIN = 130                     # 3 s, as in training
FPS = SAMPLE_RATE / HOP_LENGTH
MIN_GAP = 1.0                 # rests shorter than this are not counted as exits
TOLS = (1.0, 1.5)


def load(path):
    x, sr = sf.read(path, always_2d=True)
    x = torch.from_numpy(x.mean(1)).float()
    if sr != SAMPLE_RATE:
        x = AF.resample(x, sr, SAMPLE_RATE)
    return x / x.abs().max()


@torch.no_grad()
def window_probs(x, hop):
    mel = torch.log(_mel_transform(x.unsqueeze(0))[0] + 1e-9)
    starts = np.arange(0, mel.shape[1] - WIN + 1, hop)
    xb = torch.stack([mel[:, s:s + WIN] for s in starts]).unsqueeze(1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probs = []
    for p in CKPT:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = MODEL_MAP[ck["model_cls"]]().to(dev).eval()
        m.load_state_dict(ck["state_dict"])
        probs.append(torch.sigmoid(m(xb.to(dev))).cpu().numpy())
    return np.mean(probs, 0), starts                       # [W, 11]


def midi_activity(path, n_frames):
    act = np.zeros(n_frames, bool)
    for inst in pretty_midi.PrettyMIDI(str(path)).instruments:
        for note in inst.notes:
            act[int(note.start * FPS):int(np.ceil(note.end * FPS)) + 1] = True
    return act


def stem_activity(x, n_frames, floor_db=-35.0):
    """Active where the isolated stem is within floor_db of its loudest 23-ms frame."""
    x = np.pad(x.numpy(), (0, n_frames * HOP_LENGTH - len(x)))
    rms = np.sqrt((x.reshape(n_frames, HOP_LENGTH) ** 2).mean(1) + 1e-12)
    return 20 * np.log10(rms / rms.max()) > floor_db


def segments(active, times, min_gap):
    """[(start, end)] of active runs; gaps shorter than min_gap are bridged."""
    segs = []
    idx = np.flatnonzero(np.diff(np.r_[0, active.astype(int), 0]))
    for a, b in zip(idx[::2], idx[1::2]):
        s, e = times[a], times[b - 1]
        if segs and s - segs[-1][1] < min_gap:
            segs[-1] = (segs[-1][0], e)
        else:
            segs.append((s, e))
    return segs


def boundary_errors(gt_segs, pred_segs, t0, t1):
    """Match every ground-truth onset/offset (inside the analysed span) to the nearest predicted one."""
    res = {}
    for kind, k in (("onset", 0), ("offset", 1)):
        gt = [s[k] for s in gt_segs if t0 + 0.5 < s[k] < t1 - 0.5]     # skip piece start / end
        pr = [s[k] for s in pred_segs]
        err = [min(abs(g - p) for p in pr) if pr else np.inf for g in gt]
        res[kind] = dict(gt=[round(g, 2) for g in gt], err=[round(e, 2) for e in err])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--piece", default="schubert")
    ap.add_argument("--hop", type=float, default=0.25, help="window hop, s")
    ap.add_argument("--thr", type=float, default=0.35, help="probability threshold for window decisions")
    ap.add_argument("--min-frac", type=float, default=0.5,
                    help="window is labelled active if the instrument plays in at least this fraction of it")
    ap.add_argument("--only", nargs="*", default=None,
                    help="instrument codes to show in the detailed figure (e.g. sax); default: all")
    ap.add_argument("--no-absent", action="store_true", help="hide the absent-instruments panel")
    ap.add_argument("--tag", default="", help="suffix for the detailed figure file name")
    ap.add_argument("--title", default=None, help="title of the detailed figure ('' = no title)")
    ap.add_argument("--no-metrics", dest="show_metrics", action="store_false",
                    help="do not print the metrics next to the panels")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    d = TRIOS / args.piece
    stems = [p.stem for p in sorted(d.glob("*.mid"))]
    mix = load(d / "mix.wav")
    n_frames = int(np.ceil(len(mix) / HOP_LENGTH)) + 1
    hop = max(1, int(round(args.hop * FPS)))
    probs, starts = window_probs(mix, hop)
    centres = (starts + WIN / 2) / FPS
    frame_t = np.arange(n_frames) / FPS
    print(f"{args.piece}: {len(mix) / SAMPLE_RATE:.1f} s, stems {stems}, {len(starts)} windows (hop {hop / FPS:.2f} s)")

    report, gts, preds = {}, {}, {}
    for stem in stems:
        gt_f = midi_activity(d / f"{stem}.mid", n_frames)
        en_f = stem_activity(load(d / f"{stem}.wav"), n_frames)
        agree = float(np.mean(gt_f == en_f))
        cls = STEM2CLS.get(stem)
        print(f"  {stem:10s} MIDI vs stem-energy agreement {agree:.1%}" + ("" if cls else "  (not an IRMAS class)"))
        if cls is None:
            continue
        k = CLASSES.index(cls)
        frac = np.array([gt_f[s:s + WIN].mean() for s in starts])
        y = frac >= args.min_frac
        p = probs[:, k]
        pred = p >= args.thr
        tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1); f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan")
        gt_segs = segments(gt_f, frame_t, MIN_GAP)
        pr_segs = segments(pred, centres, MIN_GAP)
        b = boundary_errors(gt_segs, pr_segs, centres[0], centres[-1])
        all_err = np.array(b["onset"]["err"] + b["offset"]["err"])
        hits = {f"within_{t:g}s": float(np.mean(all_err <= t)) if len(all_err) else float("nan") for t in TOLS}
        report[cls] = dict(auc=auc, precision=prec, recall=rec, f1=f1, active_share=float(y.mean()),
                           mean_abs_boundary_err=float(np.mean(all_err)) if len(all_err) else float("nan"),
                           **hits, gt_segments=[(round(a, 2), round(c, 2)) for a, c in gt_segs],
                           pred_segments=[(round(a, 2), round(c, 2)) for a, c in pr_segs], boundaries=b)
        gts[cls] = (gt_f, y)
        preds[cls] = pred
        print(f"  {UA[cls]:12s} AUC {auc:.3f}  P {prec:.2f} R {rec:.2f} F1 {f1:.2f}  "
              f"boundary |err| {report[cls]['mean_abs_boundary_err']:.2f} s, "
              + ", ".join(f"<= {t:g} s: {hits[f'within_{t:g}s']:.0%}" for t in TOLS))
        print(f"      GT  segments: {report[cls]['gt_segments']}")
        print(f"      pred segments: {report[cls]['pred_segments']}")

    absent = [c for c in CLASSES if c not in report]
    fa = {c: dict(max_prob=float(probs[:, CLASSES.index(c)].max()),
                  share_above_thr=float((probs[:, CLASSES.index(c)] >= args.thr).mean())) for c in absent}
    worst = sorted(fa.items(), key=lambda kv: -kv[1]["max_prob"])[:3]
    print("  absent instruments, highest probabilities:",
          ", ".join(f"{UA[c]} max {v['max_prob']:.2f} ({v['share_above_thr']:.0%} windows >= thr)" for c, v in worst))

    # ── figure ───────────────────────────────────────────────────────────────
    OUT.mkdir(parents=True, exist_ok=True)
    shown = list(report) + [worst[0][0]]
    fig, axs = plt.subplots(len(shown), 1, figsize=(11, 1.7 * len(shown)), sharex=True)
    for ax, c in zip(axs, shown):
        k = CLASSES.index(c)
        if c in gts:
            gt_f, _ = gts[c]
            ax.fill_between(frame_t, 0, gt_f.astype(float), step="mid", color="#9ecae1", alpha=0.6,
                            label="звучить (MIDI-партитура)")
        ax.plot(centres, probs[:, k], color="#d62728", lw=1.8, label="ймовірність моделі (вікно 3 с)")
        ax.axhline(args.thr, color="k", ls=":", lw=1)
        ax.set_ylim(0, 1.05); ax.set_ylabel(UA[c], rotation=0, ha="right", va="center")
        ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0,5", "1"])
        ax.grid(alpha=0.25)
    axs[0].legend(loc="upper right", fontsize=8, ncol=2)
    axs[-1].set_xlabel("Час, с (ймовірність віднесено до центру вікна)")
    axs[0].set_title(f"TRIOS, {args.piece}: присутність інструментів у часі", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / f"{args.piece}_timeline.png", dpi=160)
    titles = {"schubert": "Тріо Шуберта (набір TRIOS): коли звучить кожен інструмент і що бачить модель",
              "take_five": "«Take Five» (набір TRIOS): коли звучить саксофон і що бачить модель"}
    stem_of = {v: k for k, v in STEM2CLS.items()}
    notes = {c: [(n.start, n.end, n.pitch) for i in pretty_midi.PrettyMIDI(str(d / f"{stem_of[c]}.mid")).instruments
                 for n in i.notes] for c in report}
    plot_detailed(args, args.title if args.title is not None else titles.get(args.piece, f"TRIOS, {args.piece}"), f"{args.piece}_visual{args.tag}.png",
                  mix, probs, centres, frame_t, gts, preds, report, fa, notes)
    (OUT / f"{args.piece}_report.json").write_text(json.dumps(
        dict(piece=args.piece, hop_s=hop / FPS, thr=args.thr, min_frac=args.min_frac, instruments=report,
             absent=fa), ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", OUT / f"{args.piece}_timeline.png")


COL = {"gt": "#9ecae1", "pred": "#fd8d3c", "prob": "#d62728", "note": "#08519c"}


def plot_detailed(args, title, out_name, mix, probs, centres, frame_t, gts, preds, report, fa, notes_by_cls):
    """Spectrogram + per instrument: score notes, ground-truth activity, model probability and decisions."""
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    insts = [c for c in report if not args.only or c in args.only]
    dur = len(mix) / SAMPLE_RATE
    hr = [1.6] * len(insts) + ([] if args.no_absent else [1.0])
    H = sum(hr) * 1.25 + 1.5                         # panels + title + legend, inches
    fig, axs = plt.subplots(len(hr), 1, figsize=(12, H), sharex=True,
                            gridspec_kw=dict(height_ratios=hr, hspace=0.12))
    axs = np.atleast_1d(axs)
    comma = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    if title:
        axs[0].set_title(title, fontsize=12)

    for ax, c in zip(axs[:len(insts)], insts):
        k = CLASSES.index(c)
        gt_f, _ = gts[c]
        # ground truth band and the score notes (pitch mapped into the panel)
        ax.fill_between(frame_t, 0, gt_f * 1.0, step="mid", color=COL["gt"], alpha=0.45, lw=0)
        notes = notes_by_cls[c]
        lo, hi = min(n[2] for n in notes), max(n[2] for n in notes)
        for s0, e0, pitch in notes:
            y = 0.08 + 0.84 * (pitch - lo) / max(hi - lo, 1)
            ax.plot([s0, e0], [y, y], color=COL["note"], lw=1.2, alpha=0.55, solid_capstyle="butt")
        # model
        ax.plot(centres, probs[:, k], color=COL["prob"], lw=2)
        ax.axhline(args.thr, color="k", ls=":", lw=1)
        # model decisions as a strip under the panel
        pr = preds[c]
        ax.fill_between(centres, -0.16, -0.04, where=pr, step="mid", color=COL["pred"], lw=0)
        ax.fill_between(frame_t, -0.30, -0.18, where=gt_f, step="mid", color=COL["gt"], lw=0)
        ax.set_ylim(-0.33, 1.05)
        ax.set_yticks([-0.24, -0.10, 0, args.thr, 1])
        ax.set_yticklabels(["партитура", "модель", "0", f"{args.thr:g}".replace(".", ","), "1"])
        for lab in ax.get_yticklabels()[:2]:
            lab.set_fontsize(7.5)
        ax.set_ylabel(UA[c], rotation=0, ha="right", va="center", fontsize=11)
        r = report[c]
        if getattr(args, "show_metrics", True):
            ax.text(1.005, 0.5, f"AUC {r['auc']:.2f}\nточність {r['precision']:.2f}\nповнота {r['recall']:.2f}\n"
                    f"похибка меж\n{r['mean_abs_boundary_err']:.1f} с".replace(".", ","),
                    transform=ax.transAxes, va="center", fontsize=8.5)
        ax.grid(axis="x", alpha=0.25)

    ax = axs[-1]
    absent = sorted(fa, key=lambda c: -fa[c]["max_prob"])
    if args.no_absent:
        absent = []
    if absent:
        for c in absent[1:]:
            ax.plot(centres, probs[:, CLASSES.index(c)], color="0.75", lw=1)
        c0 = absent[0]
        ax.plot(centres, probs[:, CLASSES.index(c0)], color="0.25", lw=1.8)
        ax.axhline(args.thr, color="k", ls=":", lw=1)
        ax.set_ylim(0, 1.05); ax.set_yticks([0, 1])
        ax.set_ylabel("Відсутні\nінструменти", rotation=0, ha="right", va="center")
        ax.text(centres[np.argmax(probs[:, CLASSES.index(c0)])], 0.75, UA[c0], ha="center", fontsize=8.5, color="0.25")
    ax.set_xlabel("Час, с")
    ax.xaxis.set_major_formatter(comma)
    ax.set_xlim(0, dur)
    ax.grid(axis="x", alpha=0.25)

    handles = [Patch(color=COL["gt"], alpha=0.6, label="звучить за партитурою"),
               Line2D([], [], color=COL["note"], lw=1.5, label="ноти партитури (висота в межах панелі)"),
               Line2D([], [], color=COL["prob"], lw=2, label="ймовірність моделі (вікно 3 с, центр вікна)"),
               Line2D([], [], color="k", ls=":", label=f"поріг {args.thr:g}".replace(".", ",")),
               Patch(color=COL["pred"], label="модель: звучить (ймовірність не менша за поріг)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.05 / H))
    fig.subplots_adjust(left=0.17, right=0.88 if getattr(args, "show_metrics", True) else 0.97,
                        top=1 - 0.45 / H, bottom=1.25 / H)
    fig.savefig(OUT / out_name, dpi=170)
    print("saved", OUT / out_name)


if __name__ == "__main__":
    main()
