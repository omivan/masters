"""
Temporal validation on URMP (University of Rochester Multi-Modal Music Performance dataset):
classical duets / trios recorded part by part, with note-level annotations
(Notes_<k>_<inst>_<piece>.txt: onset [s], frequency [Hz], duration [s]).

The copy used here is the 16-kHz version from the Hugging Face dataset J1mmymm/MIMuT_Data_v2
(data/urmp/urmp_yourmt3_16k); it is upsampled to 22.05 kHz, so the mel bands above 8 kHz are empty.

Evaluation is the same as in temporal_validation.py (TRIOS): sliding 3-s window with a fine hop,
window ground truth from the note annotations, AUC / precision / recall / F1 and the timing of
entries and exits of every instrument.

Usage:
    python src/temporal_validation_urmp.py                         # all downloaded pieces, summary
    python src/temporal_validation_urmp.py --piece 10_March_tpt_sax --plot
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import temporal_validation as tv  # noqa: E402
from dataset import CLASSES  # noqa: E402

URMP = tv.ROOT / "data" / "URMP16k"
ABBR = {"vn": "vio", "vc": "cel", "fl": "flu", "cl": "cla", "tpt": "tru", "sax": "sax"}   # others not in IRMAS
UA_PIECE = {"Jupiter": "Юпітер", "Dance": "Танець", "Spring": "Весна", "Jesus": "Ісус, радість моя",
            "March": "Марш", "Nocturne": "Ноктюрн", "Pavane": "Павана"}


def note_activity(path, n_frames):
    act = np.zeros(n_frames, bool)
    notes = []
    for line in path.read_text().split("\n"):
        parts = line.split()
        if len(parts) < 3:
            continue
        on, f0, dur = map(float, parts[:3])
        act[int(on * tv.FPS):int(np.ceil((on + dur) * tv.FPS)) + 1] = True
        notes.append((on, on + dur, 12 * np.log2(f0 / 440.0) + 69))
    return act, notes


def evaluate(piece, hop_s=0.25, thr=0.35, min_frac=0.5, plot=False, only=None, tag="", show_metrics=True, title=None, no_absent=False):
    d = URMP / piece
    mix = tv.load(next(d.glob("AuMix_*.wav")))
    n_frames = int(np.ceil(len(mix) / tv.HOP_LENGTH)) + 1
    hop = max(1, int(round(hop_s * tv.FPS)))
    probs, starts = tv.window_probs(mix, hop)
    centres = (starts + tv.WIN / 2) / tv.FPS
    frame_t = np.arange(n_frames) / tv.FPS

    gt, notes = {}, {}
    for p in sorted(d.glob("Notes_*.txt")):
        cls = ABBR.get(p.name.split("_")[2])
        if cls is None:
            continue
        a, nn = note_activity(p, n_frames)
        gt[cls] = gt.get(cls, np.zeros(n_frames, bool)) | a
        notes.setdefault(cls, []).extend(nn)

    report, gts, preds = {}, {}, {}
    for cls, gt_f in gt.items():
        k = CLASSES.index(cls)
        y = np.array([gt_f[s:s + tv.WIN].mean() for s in starts]) >= min_frac
        p = probs[:, k]
        pred = p >= thr
        tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1); f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan")
        gs, ps = tv.segments(gt_f, frame_t, tv.MIN_GAP), tv.segments(pred, centres, tv.MIN_GAP)
        b = tv.boundary_errors(gs, ps, centres[0], centres[-1])
        err = np.array(b["onset"]["err"] + b["offset"]["err"])
        report[cls] = dict(auc=auc, precision=prec, recall=rec, f1=f1, active_share=float(y.mean()),
                           mean_abs_boundary_err=float(err.mean()) if len(err) else float("nan"),
                           n_boundaries=int(len(err)))
        gts[cls], preds[cls] = (gt_f, y), pred
    fa = {c: dict(max_prob=float(probs[:, CLASSES.index(c)].max()),
                  share_above_thr=float((probs[:, CLASSES.index(c)] >= thr).mean()))
          for c in CLASSES if c not in report}

    if plot:
        name = piece.split("_")[1]
        insts = ", ".join(tv.UA[c].lower() for c in report)
        if title is None:
            title = f"«{UA_PIECE.get(name, name)}» (набір URMP; {insts}): коли звучить кожен інструмент і що бачить модель"
        args = SimpleNamespace(thr=thr, only=only, no_absent=no_absent, show_metrics=show_metrics)
        tv.OUT.mkdir(parents=True, exist_ok=True)
        tv.plot_detailed(args, title, f"urmp_{piece}{tag}.png", mix, probs, centres, frame_t,
                         gts, preds, report, fa, notes)
    return dict(piece=piece, duration=len(mix) / tv.SAMPLE_RATE, instruments=report, absent=fa)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--piece", nargs="*", default=None)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--thr", type=float, default=0.35)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pieces = args.piece or sorted(p.name for p in URMP.iterdir() if p.is_dir())
    results = []
    for piece in pieces:
        r = evaluate(piece, thr=args.thr, plot=args.plot)
        results.append(r)
        worst = max(r["absent"].items(), key=lambda kv: kv[1]["max_prob"])
        print(f"{piece} ({r['duration']:.0f} s)  | false alarm: {tv.UA[worst[0]]} max {worst[1]['max_prob']:.2f} "
              f"({worst[1]['share_above_thr']:.0%} windows)")
        for c, m in r["instruments"].items():
            print(f"   {tv.UA[c]:12s} AUC {m['auc']:.2f}  P {m['precision']:.2f}  R {m['recall']:.2f}  "
                  f"F1 {m['f1']:.2f}  boundary err {m['mean_abs_boundary_err']:.2f} s ({m['n_boundaries']})  "
                  f"active {m['active_share']:.0%}")
    (tv.OUT / "urmp_report.json").write_text(json.dumps(results, ensure_ascii=False, indent=1, default=float),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
