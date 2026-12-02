"""
Final figures and tables for the thesis (all labels in Ukrainian).

Uses only saved artefacts — cached test scores (checkpoints/test_scores/*.npy),
per-epoch histories (logs/history/*.json) and the training data folders — so
it runs on the CPU in seconds and never retrains anything.

Usage:
    python src/make_figures.py                 # → plots/final/*.png, tables.md, tables.csv
    FIG_FONT=Arial FIG_OUT=plots/slides python src/make_figures.py   # same figures for the slides
"""

import csv
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from dataset import CLASSES, _scan_testing_dir  # noqa: E402

ROOT = Path(__file__).parent.parent
SCORES = ROOT / "checkpoints" / "test_scores"
HIST = ROOT / "logs" / "history"
OUT = Path(os.environ["FIG_OUT"]) if os.environ.get("FIG_OUT") else ROOT / "plots" / "final"
FONT = os.environ.get("FIG_FONT", "Times New Roman")
SLIDES = os.environ.get("FIG_SLIDES") == "1"   # shorter captions for the conference slides
TRAIN_DIR = ROOT / "data" / "IRMAS" / "training_full" / "IRMAS-TrainingData"   # all 6705 clips
TEST_DIR = ROOT / "data" / "IRMAS" / "testing"
THR = 0.35   # chosen on the validation set with synthetic mixtures (src/tune_threshold_polyval.py)
SEEDS = range(5)
RNG = np.random.default_rng(0)

UA = {"cel": "Віолончель", "cla": "Кларнет", "flu": "Флейта", "gac": "Акуст. гітара",
      "gel": "Електрогітара", "org": "Орган", "pia": "Фортепіано", "sax": "Саксофон",
      "tru": "Труба", "vio": "Скрипка", "voi": "Голос"}
NAMES = [UA[c] for c in CLASSES]

# All models are trained on the full IRMAS training set (6705 clips).
# Final model: 100 epochs, 5 runs, S2 sliding window, threshold 0.35 (chosen on the validation set with mixtures).
# Reference models: re-implemented following each paper's protocol (src/paper_repro.py),
# evaluated with the paper's own aggregation and threshold.
FINAL = "Abl_AvgPool_6705_all_seed{}"      # log-axis timbre filters, average pool, Δ/Δ², mixtures (5 runs)
REPRO = {  # label: (score file pattern, threshold of the paper)
    "Хан та ін. [відтворення]": ("HanPaper_6705_seed{}", 0.5),    # S2, θ = 0.5
    "Понс та ін. [відтворення]": ("PonsPaper_6705_seed{}", 0.2),  # mean of windows, θ = 0.2
}
PUBLISHED = {  # numbers reported in the papers (single value, their own protocol)
    "Хан та ін. [стаття]": (0.503, 0.602, 1.45),
    "Понс та ін. [стаття]": (0.516, 0.589, 0.743),
}
REF = "Abl_AvgPool"
ABLATION = [  # (config, label) — only the components proposed in this work are switched off
    ("Abl_AvgPool", "Розроблена модель"),
    ("AblA_NoMix", "без синтетичних сумішей"),
    ("AblA_MelPons", "темброві фільтри на мел-осі\n(без логарифмічної осі)"),
    ("AblA_NoOurs", "без обох складових\n(фільтри на мел-осі, без сумішей)"),
]

plt.rcParams.update({
    "font.family": FONT, "font.size": 12, "axes.titlesize": 13,
    "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150, "savefig.bbox": "tight",
})
COMMA = FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ","))
C_OURS, C_REF, C_PUB, C_GREY = "#1f77b4", "#ff7f0e", "#bbbbbb", "#7f7f7f"


def ua(v, d=3):
    return f"{v:.{d}f}".replace(".", ",")


def pm(a, d=3):
    a = np.atleast_1d(a)
    return ua(a[0], d) if len(a) == 1 else f"{ua(np.mean(a), d)} ± {ua(np.std(a, ddof=1), d)}"


def sd(a):
    a = np.atleast_1d(a)
    return np.std(a, ddof=1) if len(a) > 1 else 0.0


def sd0(a):
    """Std over runs (axis 0); zeros when there is a single run."""
    a = np.asarray(a)
    return a.std(0, ddof=1) if len(a) > 1 else np.zeros(a.shape[1:])


def runs_txt(n):
    return "1 запуск" if n == 1 else f"середнє за {n} запусками"


# ── data ────────────────────────────────────────────────────────────────────────
test_paths, labels = _scan_testing_dir(TEST_DIR)
Y = np.vstack(labels).astype(int)                     # [2874, 11]


def load_runs(pattern, need_all=True):
    """Scores of runs 0–4; None if missing (need_all) or if no run exists at all."""
    runs = []
    for s in SEEDS:
        f = SCORES / (pattern.format(s) + ".npy")
        if f.exists():
            runs.append(np.load(f))
        elif need_all:
            return None
    return runs or None


def counts(y, p):
    tp = (y & p).sum(0)
    return tp, p.sum(0) - tp, y.sum(0) - tp


def f1s(y, p):
    tp, fp, fn = counts(y, p)
    per = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    micro = 2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1)
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    return per.mean(), micro, per, prec, rec


def run_metrics(runs, thr=THR):
    out = [f1s(Y, (s >= thr).astype(int)) for s in runs]
    pm_, rm_ = [], []
    for s in runs:
        tp, fp, fn = counts(Y, (s >= thr).astype(int))
        pm_.append(tp.sum() / max(tp.sum() + fp.sum(), 1))
        rm_.append(tp.sum() / max(tp.sum() + fn.sum(), 1))
    return dict(macro=np.array([o[0] for o in out]), micro=np.array([o[1] for o in out]),
                per=np.array([o[2] for o in out]), prec=np.array([o[3] for o in out]),
                rec=np.array([o[4] for o in out]), prec_micro=np.array(pm_), rec_micro=np.array(rm_))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("  ", name)


final = load_runs(FINAL, need_all=False)
assert final is not None, "final model scores missing"
M = run_metrics(final)
NR = len(final)                                    # number of runs of the final model
RUNS = runs_txt(NR)
tables = []   # (title, header, rows)

# ── 1. data: class balance ─────────────────────────────────────────────────────
n_train = np.array([len(list((TRAIN_DIR / c).glob("*.wav"))) for c in CLASSES])
n_test = Y.sum(0)
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(len(CLASSES))
ax.bar(x - 0.2, n_train, 0.4, label=f"навчальні фрагменти (усього {n_train.sum()})", color=C_OURS)
ax.bar(x + 0.2, n_test, 0.4, label=f"тестові записи 5–20 с, де звучить інструмент (усього записів {len(Y)})",
       color=C_REF)
ax.set_xticks(x, NAMES, rotation=35, ha="right")
ax.set_ylabel("Кількість")
ax.set_ylim(0, 1350)
ax.set_title("Розподіл класів у навчальній і тестовій вибірках IRMAS")
ax.legend(loc="upper left")
save(fig, "01_rozpodil_klasiv.png")
card = Y.sum(1)

# same picture in duration: minutes of audio per class
import soundfile as sf  # noqa: E402
dur_test = np.array([sf.info(str(p)).duration for p in test_paths])                       # seconds
dur_train = np.array([sum(sf.info(str(w)).duration for w in (TRAIN_DIR / c).glob("*.wav")) for c in CLASSES])
min_train, min_test = dur_train / 60, (Y * dur_test[:, None]).sum(0) / 60
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
ax = axes[0]
ax.bar(x - 0.2, min_train, 0.4, color=C_OURS,
       label=f"навчальні фрагменти по 3 с (усього {ua(dur_train.sum() / 3600, 1)} год)")
ax.bar(x + 0.2, min_test, 0.4, color=C_REF,
       label=f"тестові записи 5–20 с, де звучить інструмент (усього записів {ua(dur_test.sum() / 3600, 1)} год)")
ax.set_xticks(x, NAMES, rotation=35, ha="right")
ax.set_ylabel("Тривалість, хв")
ax.set_ylim(0, max(min_train.max(), min_test.max()) * 1.3)
ax.set_title("Сумарна тривалість звучання за класами")
ax.legend(loc="upper left", fontsize=10)
ax = axes[1]
ax.hist(dur_test, bins=np.arange(4, 21.5, 1), color=C_REF, edgecolor="white",
        label=f"тестові записи: середня тривалість {ua(dur_test.mean(), 1)} с,\n"
              f"від {ua(dur_test.min(), 1)} до {ua(dur_test.max(), 1)} с")
ax.set_xlabel("Тривалість тестового запису, с")
ax.set_ylabel("Кількість записів")
ax.set_ylim(0, 2300)
ax.set_title("Тривалості тестових записів")
ax.legend(loc="upper left", fontsize=9)
save(fig, "01b_tryvalist_za_klasamy.png")
tables.append(("Таблиця. Тривалість звучання за класами (хв)", ["Інструмент", "Навчальна частина", "Тестова частина"],
               [[n, ua(a, 1), ua(b, 1)] for n, a, b in zip(NAMES, min_train, min_test)]
               + [["Усього (тест — тривалість записів без повторів)", ua(dur_train.sum() / 60, 1),
                   ua(dur_test.sum() / 60, 1)]]))

tables.append(("Таблиця. Розподіл класів IRMAS", ["Інструмент", "Навчальні фрагменти", "Тестові записи"],
               [[n, int(a), int(b)] for n, a, b in zip(NAMES, n_train, n_test)]
               + [["Усього", int(n_train.sum()), f"{len(Y)} (у середньому {ua(card.mean(), 2)} інстр./запис)"]]))

# ── 2. per-class precision / recall / F1 ───────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4.5))
w = 0.27
for k, (key, lab, col) in enumerate([("prec", "Точність", "#2ca02c"), ("rec", "Повнота", "#d62728"),
                                     ("per", "F1-міра", C_OURS)]):
    ax.bar(x + (k - 1) * w, M[key].mean(0), w, yerr=sd0(M[key]) if NR > 1 else None, capsize=2,
           label=lab, color=col)
ax.axhline(M["macro"].mean(), color="k", ls="--", lw=1,
           label=f"макроусереднена F1 = {ua(M['macro'].mean())}")
ax.set_xticks(x, NAMES, rotation=35, ha="right")
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(COMMA)
ax.set_title("Якість розпізнавання за класами на тестовій вибірці")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=10, frameon=False,
          title=f"поріг τ = {ua(THR, 2)}; {RUNS}" + ("; відрізок — стандартне відхилення" if NR > 1 else ""),
          title_fontsize=10)
save(fig, "02_yakist_za_klasamy.png")

# threshold-free metrics: average precision and ROC AUC per class
ap = np.array([[average_precision_score(Y[:, c], s[:, c]) for c in range(11)] for s in final])
auc = np.array([[roc_auc_score(Y[:, c], s[:, c]) for c in range(11)] for s in final])
tables.append((f"Таблиця. Результати за класами (тест, {RUNS})",
               ["Інструмент", "Точність", "Повнота", f"F1 (поріг {ua(THR, 2)})", "AP", "ROC AUC"],
               [[NAMES[c], ua(M["prec"][:, c].mean()), ua(M["rec"][:, c].mean()), pm(M["per"][:, c]),
                 ua(ap[:, c].mean()), ua(auc[:, c].mean())] for c in range(11)]
               + [["Макроусереднення", ua(M["prec"].mean()), ua(M["rec"].mean()), pm(M["macro"]),
                   pm(ap.mean(1)), pm(auc.mean(1))]]))

fig, ax = plt.subplots(figsize=(10, 4))
order = np.argsort(ap.mean(0))
ax.barh(np.arange(11), ap.mean(0)[order], xerr=sd0(ap)[order] if NR > 1 else None, color=C_OURS, capsize=2,
        label=f"середня точність (AP); середнє за класами mAP = {ua(ap.mean())}")
ax.plot(auc.mean(0)[order], np.arange(11), "o", color=C_REF,
        label=f"площа під ROC-кривою (AUC); середнє за класами {ua(auc.mean())}")
ax.set_yticks(np.arange(11), [NAMES[i] for i in order])
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(COMMA)
ax.set_title("Метрики, що не залежать від порогу (тестова вибірка)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=1, title=RUNS, title_fontsize=10)
save(fig, "03_ap_auc_za_klasamy.png")

# ── 3. comparison with other models ────────────────────────────────────────────
repro = {k: run_metrics(r, thr) for k, (pat, thr) in REPRO.items()
         if (r := load_runs(pat, need_all=False)) is not None}
ens = np.mean(final, 0)
ens = ens / np.maximum(ens.max(1, keepdims=True), 1e-9)
e_mac, e_mic, *_ = f1s(Y, (ens >= THR).astype(int))
REPRO_NOTE = {"Хан та ін. [відтворення]": ("1,45 млн", "протокол статті: S2, поріг 0,5"),
              "Понс та ін. [відтворення]": ("0,84 млн", "протокол статті: середнє вікон, поріг 0,2")}
rows = [[k, "—", ua(v[0]), ua(v[1]), f"{ua(v[2], 2)} млн", "значення зі статті"]
        for k, v in PUBLISHED.items()]
rows += [[k, str(len(v["macro"])), pm(v["macro"]), pm(v["micro"]), *REPRO_NOTE[k]] for k, v in repro.items()]
rows += [["Розроблена модель", str(NR), pm(M["macro"]), pm(M["micro"]), "0,66 млн", f"S2, поріг {ua(THR, 2)} (обрано на валідаційній вибірці)"]]
if NR > 1:
    rows += [[f"Ансамбль {NR} запусків розробленої моделі", "—", ua(e_mac), ua(e_mic), f"{NR} × 0,66 млн", "довідково"]]
tables.append(("Таблиця. Порівняння з існуючими рішеннями (тестова вибірка IRMAS; "
               "усі моделі навчено на повному навчальному наборі, 6705 фрагментів)",
               ["Модель", "Запусків", "F1 макро", "F1 мікро", "Параметрів", "Примітка"], rows))
tables.append(("Таблиця. Точність і повнота: розроблена модель і відтворені моделі",
               ["Модель", "Точність мікро", "Повнота мікро", "Точність макро", "Повнота макро"],
               [[k, ua(np.mean(v["prec_micro"])), ua(np.mean(v["rec_micro"])), ua(v["prec"].mean()), ua(v["rec"].mean())]
                for k, v in list(repro.items()) + [("Розроблена модель", M)]]))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, key, title in [(axes[0], "macro", "Макроусереднена F1-міра"), (axes[1], "micro", "Мікроусереднена F1-міра")]:
    labs, vals, errs, cols, pts = [], [], [], [], []
    for k, v in PUBLISHED.items():
        labs.append(k); vals.append(v[0] if key == "macro" else v[1]); errs.append(0); cols.append(C_PUB); pts.append(None)
    for k, v in repro.items():
        labs.append(k); vals.append(v[key].mean()); errs.append(sd(v[key])); cols.append(C_REF)
        pts.append(v[key] if len(v[key]) > 1 else None)
    labs.append("Розроблена модель"); vals.append(M[key].mean()); errs.append(sd(M[key]))
    cols.append(C_OURS); pts.append(M[key])
    yy = np.arange(len(labs))
    ax.barh(yy, vals, color=cols)
    has = [i for i, e in enumerate(errs) if e]
    ax.errorbar([vals[i] for i in has], has, xerr=[errs[i] for i in has], fmt="none", ecolor="k", capsize=3)
    for i, p in enumerate(pts):
        right = vals[i] + errs[i]
        if p is not None:
            ax.plot(p, np.full(len(p), i), "k.", ms=4)
            right = max(right, p.max())
        ax.text(right + 0.006, i, ua(vals[i]), va="center", fontsize=10)
    ax.set_yticks(yy, labs)
    ax.set_xlim(0.4, 0.68 if key == "micro" else 0.58)
    ax.xaxis.set_major_formatter(COMMA)
    ax.set_title(title)
from matplotlib.patches import Patch  # noqa: E402
n_rep = sorted({len(v["macro"]) for v in repro.values()})
fig.legend(handles=[Patch(color=C_PUB, label="значення зі статей"),
                    Patch(color=C_REF, label="відтворення за протоколом статті ("
                          + ", ".join(runs_txt(n) for n in n_rep) + "; поріг зі статті)"),
                    Patch(color=C_OURS, label=f"розроблена модель ({RUNS}, τ = {ua(THR, 2)}; "
                          "відрізок — ст. відхилення, точки — окремі запуски)")],
           loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False)
save(fig, "04_porivniannia_z_modeliamy.png")

# per-class F1 heatmap: reproduced models vs ours
rows_hm = ([(f"{k}, τ = {ua(REPRO[k][1], 2)}", v["per"].mean(0)) for k, v in repro.items()]
           + [(f"Розроблена модель, τ = {ua(THR, 2)}", M["per"].mean(0))])
fig, ax = plt.subplots(figsize=(11, 2.6))
mat = np.array([r[1] for r in rows_hm])
im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        ax.text(j, i, ua(mat[i, j], 2), ha="center", va="center",
                color="white" if mat[i, j] > 0.6 else "black", fontsize=10)
ax.set_xticks(np.arange(11), NAMES, rotation=35, ha="right")
ax.set_yticks(np.arange(len(rows_hm)), [r[0] for r in rows_hm])
ax.grid(False)
ax.set_title("F1-міра за класами на тестовій вибірці")
fig.colorbar(im, ax=ax, fraction=0.02, format=COMMA, label="F1-міра")
save(fig, "05_klasy_porivniannia.png")

# ── 4. threshold sensitivity ───────────────────────────────────────────────────
thrs = np.round(np.arange(0.10, 0.91, 0.05), 2)
curves = {t: run_metrics(final, t) for t in thrs}
# validation curve: same architecture, 5 runs trained on the recording-grouped split (4863 clips),
# scored on the validation clips mixed with 0–2 other validation clips (src/tune_threshold_polyval.py)
VAL_CURVE = ROOT / "logs" / "threshold_polyval_Abl_AvgPool_ep100_rec.json"
val = json.loads(VAL_CURVE.read_text()) if VAL_CURVE.exists() else None
fig, axes = plt.subplots(1, 2 if val else 1, figsize=(13 if val else 8, 4), sharey=bool(val))
axes = np.atleast_1d(axes)
if val:
    ax = axes[0]
    vt = np.array(val["thresholds"])
    for key, lab, col in [("macro", "F1 макро", C_OURS), ("micro", "F1 мікро", C_REF)]:
        a = np.array(val[key])
        ax.plot(vt, a.mean(0), "-o", ms=3, color=col, label=lab)
        ax.fill_between(vt, a.mean(0) - sd0(a), a.mean(0) + sd0(a), color=col, alpha=0.2)
    best = vt[np.array(val["macro"]).mean(0).argmax()]
    if np.isclose(best, THR):
        ax.axvline(THR, color="k", ls="--", lw=1, label=f"обраний поріг — максимум F1 макро (τ = {ua(THR, 2)})")
    else:
        ax.axvline(best, color="k", ls=":", lw=1.2, label=f"максимум F1 макро (τ = {ua(best, 2)})")
        ax.axvline(THR, color="k", ls="--", lw=1, label=f"обраний поріг (τ = {ua(THR, 2)})")
    ax.set_title("Валідаційна вибірка" if SLIDES else "Валідаційна вибірка з синтетичними сумішами", fontsize=11)
    ax.set_xlabel("Поріг рішення τ")
    ax.xaxis.set_major_formatter(COMMA)
    ax.yaxis.set_major_formatter(COMMA)
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, title_fontsize=9,
              title=(f"навчання на 4863 фрагментах; {runs_txt(len(val['macro']))},\nсмуга — стандартне відхилення"
                     if SLIDES else
                     f"{val['n_mixtures']} сумішей по 1–3 фрагменти; навчання на 4863 фрагментах;\n"
                     f"{runs_txt(len(val['macro']))}, смуга — стандартне відхилення"))
ax = axes[-1]
for key, lab, col in [("macro", "F1 макро", C_OURS), ("micro", "F1 мікро", C_REF)]:
    m = np.array([curves[t][key].mean() for t in thrs])
    s = np.array([sd(curves[t][key]) for t in thrs])
    ax.plot(thrs, m, "-o", ms=3, color=col, label=lab)
    ax.fill_between(thrs, m - s, m + s, color=col, alpha=0.2)
ax.plot(thrs, [curves[t]["prec"].mean() for t in thrs], ":", color="#2ca02c", label="точність (макро)")
ax.plot(thrs, [curves[t]["rec"].mean() for t in thrs], ":", color="#d62728", label="повнота (макро)")
ax.axvline(THR, color="k", ls="--", lw=1, label=f"обраний поріг (τ = {ua(THR, 2)})")
ax.set_xlabel("Поріг рішення τ")
ax.xaxis.set_major_formatter(COMMA)
ax.yaxis.set_major_formatter(COMMA)
ax.set_title("Тестова вибірка" if val else "Чутливість до порогу на тестовій вибірці", fontsize=11)
ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, ncol=2, title_fontsize=9,
          title=f"розроблена модель, навчання на 6705 фрагментах;\n{RUNS}, смуга — стандартне відхилення")
if val:
    fig.suptitle("Чутливість до порогу рішення", fontsize=12, y=1.02)
    tables.append(("Таблиця. F1-міра залежно від порогу: валідаційна вибірка з сумішами та тестова вибірка",
                   ["Поріг", "Валідаційна, F1 макро", "Валідаційна, F1 мікро", "Тестова, F1 макро", "Тестова, F1 мікро"],
                   [[ua(t, 2), ua(np.mean(np.array(val["macro"])[:, i])), ua(np.mean(np.array(val["micro"])[:, i])),
                     pm(curves[t]["macro"]), pm(curves[t]["micro"])]
                    for i, t in enumerate(vt) if t in curves and 0.2 <= t <= 0.6]))
save(fig, "06_chutlyvist_do_porogu.png")

# ── 5. by number of instruments in the recording ───────────────────────────────
groups = [(1, "1"), (2, "2"), (3, "3"), (4, "4 і більше")]
res = []
for k, lab in groups:
    idx = card == k if k < 4 else card >= 4
    vals = []
    for s in final:
        p = (s[idx] >= THR).astype(int)
        y = Y[idx]
        tp, fp, fn = counts(y, p)
        prec = tp.sum() / max(tp.sum() + fp.sum(), 1)
        rec = tp.sum() / max(tp.sum() + fn.sum(), 1)
        vals.append((prec, rec, 2 * prec * rec / max(prec + rec, 1e-9), p.sum(1).mean()))
    vals = np.array(vals)
    res.append((lab, idx.sum(), vals.mean(0), sd0(vals)))
fig, ax = plt.subplots(figsize=(8, 4))
xx = np.arange(len(res))
for j, (lab, col) in enumerate([("точність", "#2ca02c"), ("повнота", "#d62728"), ("F1 мікро", C_OURS)]):
    ax.bar(xx + (j - 1) * 0.27, [r[2][j] for r in res], 0.27, yerr=[r[3][j] for r in res], capsize=2,
           color=col, label=lab)
ax.set_xticks(xx, [f"{r[0]}\n({r[1]} записів)" for r in res])
ax.set_xlabel("Кількість інструментів у тестовому записі")
ax.set_ylim(0, 1.12)
ax.yaxis.set_major_formatter(COMMA)
ax.set_title("Якість залежно від кількості інструментів у записі")
ax.legend(loc="upper center", ncol=3, title_fontsize=10,
          title=f"тестова вибірка, мікроусереднення; поріг τ = {ua(THR, 2)}; {RUNS}")
save(fig, "07_kilkist_instrumentiv.png")
tables.append((f"Таблиця. Якість залежно від кількості інструментів у записі (тест, поріг {ua(THR, 2)})",
               ["Інструментів у записі", "Записів", "Точність", "Повнота", "F1 мікро", "Передбачено інстр. (у середньому)"],
               [[r[0], int(r[1]), ua(r[2][0]), ua(r[2][1]), ua(r[2][2]), ua(r[2][3], 2)] for r in res]))

# ── 6. false alarms: which instrument is "heard" instead ───────────────────────
fa = np.zeros((11, 11))
for s in final:
    p = (s >= THR).astype(int)
    for a in range(11):
        has_a = Y[:, a] == 1
        fa[a] += ((p == 1) & (Y == 0) & has_a[:, None]).sum(0) / max(has_a.sum(), 1)
fa /= len(final)
fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(fa, cmap="Reds", vmin=0)
for i in range(11):
    for j in range(11):
        if fa[i, j] >= 0.05:
            ax.text(j, i, ua(fa[i, j], 2), ha="center", va="center", fontsize=8,
                    color="white" if fa[i, j] > 0.2 else "black")
ax.set_xticks(np.arange(11), NAMES, rotation=45, ha="right")
ax.set_yticks(np.arange(11), NAMES)
ax.set_xlabel("Хибно розпізнаний інструмент")
ax.set_ylabel("Інструмент, що справді звучить у записі")
ax.grid(False)
ax.set_title("Хибні спрацювання на тестовій вибірці")
fig.colorbar(im, ax=ax, fraction=0.04, format=COMMA,
             label=f"частка записів рядка, у яких хибно названо інструмент стовпця (τ = {ua(THR, 2)})")
save(fig, "08_hybni_spratsiuvannia.png")

# ── 7. ablation (needs the Abl_* runs) ─────────────────────────────────────────


def paired_bootstrap(runs_a, runs_b, n=2000):
    """95% CI of macro-F1(a) − macro-F1(b) over test recordings (scores averaged over runs)."""
    pa = np.stack([(s >= THR) for s in runs_a]).astype(int)   # [R, N, C]
    pb = np.stack([(s >= THR) for s in runs_b]).astype(int)
    diffs = []
    for _ in range(n):
        idx = RNG.integers(0, len(Y), len(Y))
        y = Y[idx]
        da = np.mean([f1s(y, pa[r, idx])[0] for r in range(len(pa))])
        db = np.mean([f1s(y, pb[r, idx])[0] for r in range(len(pb))])
        diffs.append(da - db)
    return np.percentile(diffs, [2.5, 97.5])


abl = {}
for cfg, lab in ABLATION:
    # full training set, 100 epochs; 1 run each (the max-pooling variant has 5)
    runs = load_runs(f"{cfg}_6705_all_seed{{}}", need_all=False)
    if runs is not None:
        abl[cfg] = (lab, run_metrics(runs), runs)
if REF in abl and len(abl) > 1:
    ref_runs = abl[REF][2]
    ref_mac = abl[REF][1]["macro"]
    # run-to-run noise: spread of the final model's own runs
    noise, noise_src = (sd(ref_mac), f"{len(ref_runs)} запусків розробленої моделі") if len(ref_runs) > 1 else (0.0, "")
    rows, labs, means, pts, cols = [], [], [], [], []
    for cfg, (lab, m, runs) in abl.items():
        d = m["macro"].mean() - ref_mac.mean()
        ci = paired_bootstrap(ref_runs, runs) if cfg != REF else None
        rows.append([lab.replace("\n", " "), str(len(runs)), pm(m["macro"]), pm(m["micro"]),
                     "—" if cfg == REF else ua(d, 3).replace("-", "−"),
                     "—" if ci is None else f"[{ua(-ci[1])}; {ua(-ci[0])}]".replace("-", "−")])
        labs.append(lab); means.append(m["macro"].mean())
        pts.append(m["macro"]); cols.append(C_OURS if cfg == REF else C_GREY)
    tables.append((f"Таблиця. Аналіз внеску складових (навчання на 6705 фрагментах, 100 епох, поріг {ua(THR, 2)}). "
                   "Різниця = F1 зміненої конфігурації − F1 розробленої моделі; "
                   "95% інтервал різниці — бутстреп за тестовими записами. "
                   f"Типовий розкид між запусками: ±{ua(noise)} ({noise_src})",
                   ["Конфігурація", "Запусків", "F1 макро", "F1 мікро", "Різниця з розробленою моделлю",
                    "95% довірчий інтервал різниці"], rows))
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(labs) + 1.4))
    yy = np.arange(len(labs))[::-1]
    r0 = ref_mac.mean()
    if noise:
        ax.axvspan(r0 - 2 * noise, r0 + 2 * noise, color=C_OURS, alpha=0.12,
                   label=f"розроблена модель ± 2 ст. відхилення між запусками (±{ua(2 * noise)})")
    ax.barh(yy, means, color=cols)
    for i, p in zip(yy, pts):
        if len(p) > 1:
            ax.plot(p, np.full(len(p), i), "k.", ms=4)
    for i, m_, p in zip(yy, means, pts):
        ax.text(max(m_, np.max(p)) + 0.002, i, ua(m_), fontsize=10, va="center")
    ax.axvline(r0, color=C_OURS, ls="--", lw=1)
    for (k, v), ls in zip(PUBLISHED.items(), (":", "-.")):
        ax.axvline(v[0], color=C_GREY, ls=ls, lw=1.2, label=f"{k.replace(' [стаття]', '')}, стаття ({ua(v[0])})")
    ax.set_yticks(yy, labs)
    ax.set_xlim(min(means) - 0.03, max(max(np.max(p) for p in pts), r0 + 2 * noise) + 0.03)
    ax.xaxis.set_major_formatter(COMMA)
    ax.set_xlabel("Макроусереднена F1-міра на тестовій вибірці")
    ax.set_title("Внесок запропонованих складових моделі")
    handles, _ = ax.get_legend_handles_labels()
    handles = [Patch(color=C_OURS, label=f"розроблена модель: {runs_txt(len(ref_runs))} (точки — окремі запуски)"),
               Patch(color=C_GREY, label="конфігурація без складової: "
                     + runs_txt(min(len(r) for c, (_, _, r) in abl.items() if c != REF)))] + handles
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, fontsize=9, frameon=False,
              title=f"навчання на 6705 фрагментах, 100 епох; поріг τ = {ua(THR, 2)}", title_fontsize=9)
    save(fig, "09_abliatsiia.png")

# ── 8. learning curves (needs logs/history) ────────────────────────────────────


def load_hist(stem):
    """Per-epoch histories of the available runs 0–4 (None if there is none)."""
    hs = [json.loads(f.read_text()) for s in SEEDS if (f := HIST / f"{stem}_seed{s}.json").exists()]
    return {k: np.array([h[k] for h in hs]) for k in hs[0]} if hs else None


# Learning curves need a held-out validation set, so they come from the runs with the
# recording-grouped 80/20 split (4863 training / 1238 validation clips), not the full-data runs.
# the _h035 runs record the per-epoch validation F1 at the chosen threshold 0.35 (older _ep100 runs: 0.5)
H_STEM, H_THR = ("Abl_AvgPool_h035_rec", 0.35) if load_hist("Abl_AvgPool_h035_rec") is not None \
    else ("Abl_AvgPool_ep100_rec", 0.5)
curves_cfg = [(H_STEM, "Розроблена модель", C_OURS)]   # only the final model for now
hists = [(lab, col, h) for stem, lab, col in curves_cfg if (h := load_hist(stem)) is not None]
if hists:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for lab, col, h in hists:
        ep = h["epoch"][0]
        n = len(h["epoch"])
        m = h["val_f1_macro"].mean(0)
        axes[0].plot(ep, m, color=col, lw=2 if col == C_OURS else 1.2,
                     label=f"{lab} ({runs_txt(n)}" + ("; смуга — ст. відхилення)" if n > 1 else ")"))
        if n > 1:
            s = h["val_f1_macro"].std(0, ddof=1)
            axes[0].fill_between(ep, m - s, m + s, color=col, alpha=0.2)
        one = len(hists) == 1
        axes[1].plot(ep, h["val_loss"].mean(0), color=col,
                     label="валідаційна вибірка" if one else f"{lab}: валідаційна")
        axes[1].plot(ep, h["train_loss"].mean(0), color=col, ls="--",
                     label="навчальна вибірка (із сумішами)" if one else f"{lab}: навчальна")
    axes[0].set_title("Макроусереднена F1-міра на валідаційній вибірці")
    axes[0].set_xlabel("Епоха")
    axes[0].yaxis.set_major_formatter(COMMA)
    axes[0].legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False, title_fontsize=9,
                   title=f"навчання: 4863 фрагменти, валідація: 1238\n(поділ за записами); поріг τ = {ua(H_THR, 2)}")
    axes[1].set_title("Функція втрат (бінарна перехресна ентропія)")
    axes[1].set_xlabel("Епоха")
    axes[1].yaxis.set_major_formatter(COMMA)
    axes[1].legend(fontsize=9, title=f"середнє за {len(hists[0][2]['epoch'])} запусками", title_fontsize=9)
    save(fig, "11_kryvi_navchannia.png")

# ── tables ──────────────────────────────────────────────────────────────────────
md = []
with open(OUT / "tables.csv", "w", newline="", encoding="utf-8-sig") as f:
    wr = csv.writer(f, delimiter=";")
    for title, head, rows in tables:
        md += [f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]
        wr.writerow([title]); wr.writerow(head); wr.writerows(rows); wr.writerow([])
(OUT / "tables.md").write_text("\n".join(md), encoding="utf-8")
print("   tables.md, tables.csv")
