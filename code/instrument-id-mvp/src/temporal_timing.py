"""
Timing accuracy: how precisely does the model hit the moments when an instrument ENTERS and STOPS?

Recordings: every annotated recording that contains only instruments of the 11 IRMAS classes
(16 URMP pieces + the Schubert trio from TRIOS).

Ground-truth activity comes from the note annotations; rests shorter than MIN_GAP are bridged, so a
boundary is a real entry (onset) or exit (offset) of the instrument. The model is run with a 3-s
window and a 0.25-s hop; its decision (probability >= THR) is assigned to the window centre, predicted
rests shorter than MIN_GAP are bridged and predicted segments shorter than MIN_DUR are dropped.

Boundary evaluation (as in onset-detection evaluation): ground-truth and predicted boundaries of the
same type are matched one-to-one, closest pairs first, up to MAX_DIST. A ground-truth boundary counts
as hit at tolerance t if its match is within t seconds. Reported per tolerance (0.5 / 1 / 1.5 s):
boundary precision, recall and F-measure; for matched boundaries: mean and median absolute error and
the mean signed error (positive = the model is late). Boundaries closer than half a window to the
start or end of the recording are not evaluated: no window is centred there.

Usage:
    python src/temporal_timing.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pretty_midi

sys.path.insert(0, str(Path(__file__).parent))
import temporal_validation as tv  # noqa: E402
import temporal_validation_urmp as tu  # noqa: E402
from temporal_summary import PURE_URMP  # noqa: E402

THR, MIN_GAP, MIN_DUR, MAX_DIST = 0.35, 1.0, 1.0, 3.0
TOLS = (0.5, 1.0, 1.5)
CACHE = tv.OUT / "cache"


def load_recording(name):
    """mix, {cls: frame activity}, title"""
    if name == "schubert":
        d = tv.TRIOS / "schubert"
        mix = tv.load(d / "mix.wav")
        n = int(np.ceil(len(mix) / tv.HOP_LENGTH)) + 1
        gt = {tv.STEM2CLS[s]: tv.midi_activity(d / f"{s}.mid", n) for s in ("violin", "cello", "piano")}
        return mix, gt, "Тріо Шуберта (TRIOS)"
    d = tu.URMP / name
    mix = tv.load(next(d.glob("AuMix_*.wav")))
    n = int(np.ceil(len(mix) / tv.HOP_LENGTH)) + 1
    gt = {}
    for p in sorted(d.glob("Notes_*.txt")):
        cls = tu.ABBR.get(p.name.split("_")[2])
        if cls:
            gt[cls] = gt.get(cls, np.zeros(n, bool)) | tu.note_activity(p, n)[0]
    piece = name.split("_")[1]
    return mix, gt, f"«{tu.UA_PIECE.get(piece, piece)}» (URMP, {name.split('_', 2)[2].replace('_', ', ')})"


def probs_cached(name, mix):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}.npz"
    if f.exists():
        z = np.load(f)
        return z["probs"], z["starts"]
    hop = max(1, int(round(0.25 * tv.FPS)))
    probs, starts = tv.window_probs(mix, hop)
    np.savez(f, probs=probs, starts=starts)
    return probs, starts


def pred_segments(pred, centres):
    segs = tv.segments(pred, centres, MIN_GAP)
    return [(a, b) for a, b in segs if b - a >= MIN_DUR]


def match(gt, pr):
    """One-to-one matching, closest pairs first. Returns list of (gt, pred) and unmatched lists."""
    pairs = sorted(((abs(g - p), i, j) for i, g in enumerate(gt) for j, p in enumerate(pr) if abs(g - p) <= MAX_DIST))
    used_g, used_p, m = set(), set(), []
    for _, i, j in pairs:
        if i not in used_g and j not in used_p:
            used_g.add(i); used_p.add(j); m.append((gt[i], pr[j]))
    return m, [g for i, g in enumerate(gt) if i not in used_g], [p for j, p in enumerate(pr) if j not in used_p]


def boundaries(name):
    mix, gt, title = load_recording(name)
    probs, starts = probs_cached(name, mix)
    centres = (starts + tv.WIN / 2) / tv.FPS
    frame_t = np.arange(len(next(iter(gt.values())))) / tv.FPS
    lo, hi = centres[0], centres[-1]
    out = {}
    for cls, gt_f in gt.items():
        pred = probs[:, tv.CLASSES.index(cls)] >= THR
        gs, ps = tv.segments(gt_f, frame_t, MIN_GAP), pred_segments(pred, centres)
        k0 = tv.CLASSES.index(cls)
        y = np.array([gt_f[s:s + tv.WIN].mean() for s in starts]) >= 0.5
        res = {"gt_segs": gs, "pred_segs": ps,
               "window_recall": float((pred & y).sum() / max(y.sum(), 1))}
        for kind, k in (("onset", 0), ("offset", 1)):
            g = [s[k] for s in gs if lo <= s[k] <= hi]
            p = [s[k] for s in ps if lo <= s[k] <= hi]
            res[kind] = dict(zip(("matched", "missed", "false"), match(g, p)))
        out[cls] = res
    return out, title, centres, probs, gt, frame_t


def scores(items):
    """items: list of per-kind dicts with matched / missed / false."""
    m = [(g, p) for it in items for g, p in it["matched"]]
    n_gt = len(m) + sum(len(it["missed"]) for it in items)
    n_pr = len(m) + sum(len(it["false"]) for it in items)
    err = np.array([p - g for g, p in m])
    r = dict(n_gt=n_gt, n_pred=n_pr)
    for t in TOLS:
        hit = int(np.sum(np.abs(err) <= t)) if len(err) else 0
        P = hit / n_pr if n_pr else np.nan; R = hit / n_gt if n_gt else np.nan
        r[f"P@{t:g}"], r[f"R@{t:g}"] = P, R
        r[f"F@{t:g}"] = 2 * P * R / (P + R) if n_pr and n_gt and P + R > 0 else (0.0 if n_gt else np.nan)
    r["mae"] = float(np.mean(np.abs(err))) if len(err) else np.nan
    r["median_ae"] = float(np.median(np.abs(err))) if len(err) else np.nan
    r["bias"] = float(np.mean(err)) if len(err) else np.nan
    return r


def f(v, d=2):
    return "-" if v is None or not np.isfinite(v) else f"{v:.{d}f}".replace(".", ",")


def plot_boundaries(name, res, title, centres, probs, gt, frame_t, out):
    insts = list(res)
    fig, axs = plt.subplots(len(insts), 1, figsize=(12, 1.9 * len(insts) + 1.4), sharex=True)
    axs = np.atleast_1d(axs)
    for ax, c in zip(axs, insts):
        r = res[c]
        ax.fill_between(frame_t, 0.55, 0.55 + 0.35 * gt[c], step="mid", color="#9ecae1", lw=0)
        for a, b in r["pred_segs"]:
            ax.fill_between([a, b], 0.05, 0.40, color="#fd8d3c", lw=0)
        ax.plot(centres, 0.05 + 0.35 * probs[:, tv.CLASSES.index(c)], color="#d62728", lw=1, alpha=0.6)
        for kind, mk in (("onset", "^"), ("offset", "v")):
            for g, p in r[kind]["matched"]:
                ok = abs(p - g) <= 1.0
                col = "#2ca02c" if ok else "#b8860b"
                ax.plot([g, p], [0.55, 0.40], color=col, lw=1.6)
                ax.plot(g, 0.55, mk, color=col, ms=7)
                ax.text((g + p) / 2, 0.475, f"{p - g:+.1f}".replace(".", ","), fontsize=7.5, ha="center",
                        va="center", color=col, bbox=dict(fc="white", ec="none", pad=0.3))
            for g in r[kind]["missed"]:
                ax.plot(g, 0.55, mk, color="#d62728", ms=8, mfc="none", mew=1.5)
            for p in r[kind]["false"]:
                ax.plot(p, 0.40, "x", color="0.4", ms=7, mew=1.5)
        ax.set_ylim(0, 1); ax.set_yticks([0.225, 0.725]); ax.set_yticklabels(["модель", "партитура"], fontsize=8)
        ax.set_ylabel(tv.UA[c], rotation=0, ha="right", va="center", fontsize=11, labelpad=40)
        ax.grid(axis="x", alpha=0.25)
    axs[0].set_title(f"{title}: точність визначення вступів і згасань", fontsize=12)
    axs[-1].set_xlabel("Час, с")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Patch(color="#9ecae1", label="звучить за партитурою"), Patch(color="#fd8d3c", label="модель: звучить"),
         Line2D([], [], color="#d62728", lw=1, alpha=0.6, label="ймовірність моделі"),
         Line2D([], [], color="#2ca02c", marker="^", lw=1.6, label="межу знайдено, похибка до 1 с (підпис: похибка, с)"),
         Line2D([], [], color="#b8860b", marker="^", lw=1.6, label="межу знайдено, похибка 1–3 с"),
         Line2D([], [], color="#d62728", marker="^", ls="", mfc="none", label="межу пропущено"),
         Line2D([], [], color="0.4", marker="x", ls="", label="зайва межа моделі")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.text(0.99, 0.01, "▲ вступ   ▼ згасання", ha="right", fontsize=8.5)
    H = fig.get_figheight()
    fig.subplots_adjust(left=0.2, right=0.98, top=1 - 0.45 / H, bottom=1.15 / H, hspace=0.15)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("saved", out)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    names = PURE_URMP + ["schubert"]
    all_items, per_rec, per_inst, store = [], [], {}, {}
    for name in names:
        res, title, centres, probs, gt, frame_t = boundaries(name)
        store[name] = (res, title, centres, probs, gt, frame_t)
        items = [res[c][k] for c in res for k in ("onset", "offset")]
        all_items += items
        s = scores(items)
        per_rec.append(dict(name=name, title=title, **s))
        for c in res:
            per_inst.setdefault(c, []).extend([res[c]["onset"], res[c]["offset"]])

    lines = ["### Точність визначення вступів і згасань (записи лише з інструментами 11 класів)", "",
             f"Межа = вступ або згасання інструмента (паузи коротші за {MIN_GAP:g} с не враховано); "
             f"поріг {THR:g}; зсув > 0 означає, що модель запізнюється.".replace(".", ",", 0), ""]
    tot, on, off = scores(all_items), scores([it for c in per_inst for it in per_inst[c][0::2]]), \
        scores([it for c in per_inst for it in per_inst[c][1::2]])
    lines += ["| | Меж у партитурі | Меж у моделі | F@0,5 с | F@1 с | F@1,5 с | Повнота@1 с | Точність@1 с | Медіана похибки, с | Середня похибка, с | Зсув, с |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab, s in (("Усі межі", tot), ("Вступи", on), ("Згасання", off)):
        lines.append(f"| {lab} | {s['n_gt']} | {s['n_pred']} | {f(s['F@0.5'])} | {f(s['F@1'])} | {f(s['F@1.5'])} | "
                     f"{f(s['R@1'])} | {f(s['P@1'])} | {f(s['median_ae'])} | {f(s['mae'])} | {f(s['bias'])} |")
    seen = [res[c][k] for name in names for res in [store[name][0]] for c in res
            if res[c]["window_recall"] >= 0.5 for k in ("onset", "offset")]
    n_seen = sum(1 for name in names for c in store[name][0] if store[name][0][c]["window_recall"] >= 0.5)
    s = scores(seen)
    lines += ["", f"Лише інструменти, які модель упевнено бачить (повнота вікон не менша за 0,5; {n_seen} пар «запис, інструмент» із 35):", "",
              "| Меж у партитурі | Меж у моделі | F@0,5 с | F@1 с | F@1,5 с | Повнота@1 с | Точність@1 с | Медіана похибки, с | Зсув, с |",
              "|---|---|---|---|---|---|---|---|---|",
              f"| {s['n_gt']} | {s['n_pred']} | {f(s['F@0.5'])} | {f(s['F@1'])} | {f(s['F@1.5'])} | {f(s['R@1'])} | "
              f"{f(s['P@1'])} | {f(s['median_ae'])} | {f(s['bias'])} |"]
    lines += ["", "#### За інструментами", "",
              "| Інструмент | Меж у партитурі | F@1 с | Повнота@1 с | Точність@1 с | Медіана похибки, с | Зсув, с |",
              "|---|---|---|---|---|---|---|"]
    for c, items in sorted(per_inst.items(), key=lambda kv: -scores(kv[1])["n_gt"]):
        s = scores(items)
        lines.append(f"| {tv.UA[c]} | {s['n_gt']} | {f(s['F@1'])} | {f(s['R@1'])} | {f(s['P@1'])} | "
                     f"{f(s['median_ae'])} | {f(s['bias'])} |")
    lines += ["", "#### За записами (упорядковано за F@1 с; записи з менш ніж 4 межами внизу)", "",
              "| Запис | Меж у партитурі | Меж у моделі | F@1 с | Медіана похибки, с | Зсув, с |", "|---|---|---|---|---|---|"]
    ranked = sorted(per_rec, key=lambda r: (r["n_gt"] >= 4, np.nan_to_num(r["F@1"], nan=-1)), reverse=True)
    for r in ranked:
        lines.append(f"| {r['title']} | {r['n_gt']} | {r['n_pred']} | {f(r['F@1'])} | {f(r['median_ae'])} | {f(r['bias'])} |")
    md = "\n".join(lines)
    print(md)
    (tv.OUT / "timing_summary.md").write_text(md + "\n", encoding="utf-8")

    for r in ranked[:2]:
        plot_boundaries(r["name"], *store[r["name"]], tv.OUT / f"timing_{r['name']}.png")


if __name__ == "__main__":
    main()
