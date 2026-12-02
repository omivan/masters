"""
Temporal validation summary on every annotated recording that contains ONLY instruments of the
11 IRMAS classes: the 16 such URMP pieces and the Schubert trio from TRIOS.

For each recording and instrument: window-level AUC, precision, recall, F1 (threshold 0.35) and the
mean error of entry / exit times (see temporal_validation.py). Recordings are ranked by the mean F1
over their instruments; the two best get a detailed figure.

Usage:
    python src/temporal_summary.py
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import temporal_validation as tv  # noqa: E402
import temporal_validation_urmp as tu  # noqa: E402

PURE_URMP = ["01_Jupiter_vn_vc", "02_Sonata_vn_vn", "03_Dance_fl_cl", "04_Allegro_fl_fl", "05_Entertainer_tpt_tpt",
             "06_Entertainer_sax_sax", "08_Spring_fl_vn", "09_Jesus_tpt_vn", "10_March_tpt_sax", "12_Spring_vn_vn_vc",
             "14_Waltz_fl_fl_cl", "16_Surprise_tpt_tpt_sax", "17_Nocturne_vn_fl_cl", "18_Nocturne_vn_fl_tpt",
             "19_Pavane_cl_vn_vc", "20_Pavane_tpt_vn_vc"]
THR = 0.35


def fmt(v, d=2):
    return "-" if v is None or not np.isfinite(v) else f"{v:.{d}f}".replace(".", ",")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for piece in PURE_URMP:
        r = tu.evaluate(piece, thr=THR)
        rows.append(dict(name=piece, source="URMP", **r))
    sch = json.loads((tv.OUT / "schubert_report.json").read_text(encoding="utf-8"))
    assert abs(sch["thr"] - THR) < 1e-9, "run temporal_validation.py with --thr 0.35 first"
    rows.append(dict(name="schubert", source="TRIOS", piece="schubert", duration=53.1,
                     instruments=sch["instruments"], absent=sch["absent"]))

    table = []
    for r in rows:
        inst = r["instruments"]
        f1 = np.mean([m["f1"] for m in inst.values()])
        auc = np.nanmean([m["auc"] for m in inst.values()]) if any(np.isfinite(m["auc"]) for m in inst.values()) else np.nan
        errs = [m["mean_abs_boundary_err"] for m in inst.values() if np.isfinite(m["mean_abs_boundary_err"])]
        fa = max(r["absent"].items(), key=lambda kv: kv[1]["max_prob"])
        table.append(dict(name=r["name"], source=r["source"], duration=r["duration"],
                          instruments=", ".join(tv.UA[c] for c in inst), n_distinct=len(inst),
                          f1=f1, auc=auc, precision=np.mean([m["precision"] for m in inst.values()]),
                          recall=np.mean([m["recall"] for m in inst.values()]),
                          boundary_err=np.mean(errs) if errs else np.nan,
                          false_alarm=f"{tv.UA[fa[0]]} {fa[1]['max_prob']:.2f}".replace(".", ",")))
    table.sort(key=lambda t: -t["f1"])

    per_inst = {}
    for r in rows:
        for c, m in r["instruments"].items():
            per_inst.setdefault(c, []).append(m)
    inst_table = []
    for c, ms in per_inst.items():
        inst_table.append(dict(instrument=tv.UA[c], recordings=len(ms),
                               auc=np.nanmean([m["auc"] for m in ms]) if any(np.isfinite(m["auc"]) for m in ms) else np.nan,
                               precision=np.mean([m["precision"] for m in ms]),
                               recall=np.mean([m["recall"] for m in ms]),
                               f1=np.mean([m["f1"] for m in ms])))
    inst_table.sort(key=lambda t: -t["f1"])
    pairs = [m for r in rows for m in r["instruments"].values()]

    lines = [f"### Записи лише з інструментами 11 класів: {len(rows)} записів, "
             f"{sum(t['duration'] for t in table) / 60:.1f} хв, поріг {THR:g}".replace(".", ","), "",
             "| # | Запис | Набір | Тривалість, с | Інструменти | F1 | AUC | Точність | Повнота | Похибка меж, с | Найсильніше хибне спрацювання |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, t in enumerate(table, 1):
        lines.append(f"| {i} | {t['name']} | {t['source']} | {t['duration']:.0f} | {t['instruments']} | {fmt(t['f1'])} | "
                     f"{fmt(t['auc'])} | {fmt(t['precision'])} | {fmt(t['recall'])} | {fmt(t['boundary_err'], 1)} | {t['false_alarm']} |")
    lines += ["", "### За інструментами (середнє за записами)", "",
              "| Інструмент | Записів | AUC | Точність | Повнота | F1 |", "|---|---|---|---|---|---|"]
    for t in inst_table:
        lines.append(f"| {t['instrument']} | {t['recordings']} | {fmt(t['auc'])} | {fmt(t['precision'])} | "
                     f"{fmt(t['recall'])} | {fmt(t['f1'])} |")
    lines += ["", f"Усього пар «запис, інструмент»: {len(pairs)}; середнє F1 {fmt(np.mean([m['f1'] for m in pairs]))}, "
              f"точність {fmt(np.mean([m['precision'] for m in pairs]))}, повнота {fmt(np.mean([m['recall'] for m in pairs]))}, "
              f"AUC {fmt(np.nanmean([m['auc'] for m in pairs]))} (AUC не визначено, якщо інструмент звучить у всіх вікнах)."]
    md = "\n".join(lines)
    print(md)
    (tv.OUT / "pure_summary.md").write_text(md + "\n", encoding="utf-8")
    with open(tv.OUT / "pure_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader(); w.writerows(table)

    for t in table[:2]:
        if t["source"] == "URMP":
            tu.evaluate(t["name"], thr=THR, plot=True, tag="_top")
        else:
            print("top recording is from TRIOS: run temporal_validation.py for its figure")


if __name__ == "__main__":
    main()
