"""Significance of the ablation differences with 5 runs per configuration.

Uses the cached test scores (checkpoints/test_scores/<stem>.npy, S2-normalised, one row per
test recording). For each configuration: macro/micro F1 of every run at threshold 0.35; then,
against the final model, the Welch t-test over runs (training randomness) and the paired
bootstrap over test recordings (test-set randomness, run scores averaged as in make_figures.py).
"""
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "checkpoints" / "test_scores"
THR = 0.35
SEEDS = range(5)
CONFIGS = [
    ("Abl_AvgPool", "Розроблена модель"),
    ("AblA_NoMix", "без синтетичних сумішей"),
    ("AblA_MelPons", "тембральні фільтри на мел-осі"),
    ("AblA_NoOurs", "без обох складових"),
    ("AblA_NoDelta", "без часових похідних"),
    ("Abl_Full", "вибір максимуму в останньому блоці"),
]


def test_labels():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from dataset import _scan_testing_dir
    _, labels = _scan_testing_dir(ROOT / "data" / "IRMAS" / "testing")
    return np.vstack(labels).astype(int)


def macro_micro(y, s):
    p = (s >= THR).astype(int)
    return (f1_score(y, p, average="macro", zero_division=0),
            f1_score(y, p, average="micro", zero_division=0))


def paired_bootstrap(y, runs_a, runs_b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    pa = [(s >= THR).astype(int) for s in runs_a]
    pb = [(s >= THR).astype(int) for s in runs_b]
    d = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        fa = np.mean([f1_score(y[idx], p[idx], average="macro", zero_division=0) for p in pa])
        fb = np.mean([f1_score(y[idx], p[idx], average="macro", zero_division=0) for p in pb])
        d.append(fb - fa)
    return np.percentile(d, [2.5, 97.5])


def main():
    y = test_labels()
    runs, res = {}, {}
    for cfg, _ in CONFIGS:
        r = [np.load(f) for s in SEEDS if (f := SCORES / f"{cfg}_6705_all_seed{s}.npy").exists()]
        runs[cfg] = r
        res[cfg] = np.array([macro_micro(y, s) for s in r])
    ref = CONFIGS[0][0]
    print(f"threshold {THR}\n")
    print(f"{'configuration':<38} {'n':>2} {'macro':>15} {'micro':>15} {'diff':>7} "
          f"{'Welch p':>8} {'bootstrap 95% CI':>18}  runs")
    for cfg, lab in CONFIGS:
        m = res[cfg]
        line = (f"{lab:<38} {len(m):>2} {m[:, 0].mean():.3f} ± {m[:, 0].std(ddof=1) if len(m) > 1 else 0:.3f} "
                f"{m[:, 1].mean():.3f} ± {m[:, 1].std(ddof=1) if len(m) > 1 else 0:.3f}")
        if cfg != ref:
            d = m[:, 0].mean() - res[ref][:, 0].mean()
            p = stats.ttest_ind(m[:, 0], res[ref][:, 0], equal_var=False).pvalue if len(m) > 1 else float("nan")
            ci = paired_bootstrap(y, runs[ref], runs[cfg])
            line += f" {d:+.3f} {p:>8.3f}   [{ci[0]:+.3f}; {ci[1]:+.3f}]"
        else:
            line += " " * 38
        print(line + "  " + ", ".join(f"{v:.3f}" for v in m[:, 0]))


if __name__ == "__main__":
    main()
