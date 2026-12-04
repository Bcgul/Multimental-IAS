#!/usr/bin/env python3
"""Build the result tables and the figure of the paper from a benchmark output folder.

Reads <run>/results/*.json written by train_benchmark.py and writes to --out:
  table_results.csv    all configurations, within- and cross-subject (paper Table 3)
  table_classwise.csv  per-class results of the main fusion model on unseen drivers (paper Table 4)
  comparisons.csv      fold-wise comparisons quoted in the results text
  within_vs_cross.pdf  macro-F1 of both protocols for the main configurations (paper Figure 4)
and prints the tables as Markdown.

Usage:
    python scripts/make_tables.py --run results/paper_run --out tables
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

CLASSES = ["Alerted", "Distracted", "Drowsy", "Normal", "Relaxed", "Stressed"]

# (model key, group, input) in the order of the paper table
ROWS = [
    ("tel", "Telemetry", "Dynamics"),
    ("tel_ctx", "Telemetry", "Dynamics + scenario"),
    ("tel_all", "Telemetry", "Dynamics + scenario + position"),
    ("eeg", "Physiology", "EEG"),
    ("ppg", "Physiology", "PPG"),
    ("phys", "Physiology", "EEG + PPG"),
    ("eeg_dm", "Physiology", "EEG (m.-r.)"),
    ("ppg_dm", "Physiology", "PPG (m.-r.)"),
    ("phys_dm", "Physiology", "EEG + PPG (m.-r.)"),
    ("video", "Video", "48x48 grayscale"),
    ("tel+phys", "Fusion", "Telemetry + EEG/PPG"),
    ("tel+physdm", "Fusion", "Telemetry + EEG/PPG (m.-r.)"),
    ("tel+video", "Fusion", "Telemetry + video"),
    ("phys+video", "Fusion", "EEG/PPG + video"),
    ("tel+phys+video", "Fusion", "Telemetry + EEG/PPG + video"),
    ("tel+physdm+video", "Fusion", "Telemetry + EEG/PPG (m.-r.) + video"),
    ("telctx+phys+video", "Fusion", "Telemetry + scenario + EEG/PPG + video"),
]

# (model key, figure label)
FIGURE_ROWS = [
    ("tel", "Telemetry (dynamics)"),
    ("tel_ctx", "Telemetry + scenario ch."),
    ("phys", "EEG+PPG (raw)"),
    ("phys_dm", "EEG+PPG (mean-removed)"),
    ("video", "Video"),
    ("tel+phys", "Fusion: Tel + EEG/PPG (raw)"),
    ("tel+physdm", "Fusion: Tel + EEG/PPG (m.-r.)"),
    ("tel+physdm+video", "Fusion: Tel + EEG/PPG (m.-r.) + Video"),
]

CLASSWISE_MODEL = "tel+physdm+video"


def load_runs(run_dir):
    rs = [json.loads(p.read_text()) for p in sorted((Path(run_dir) / "results").glob("*.json"))
          if not p.name.startswith("hp_")]
    if not rs:
        raise SystemExit(f"no result files in {run_dir}/results")
    df = pd.DataFrame([dict(model=r["group"], protocol=r["protocol"], fold=r["fold"], seed=r["seed"],
                            acc=r["test"]["acc"], f1=r["test"]["f1"],
                            late_f1=r.get("late_fusion_test", {}).get("f1", np.nan)) for r in rs])
    return rs, df


def mean_sd(x, scale=1.0, digits=3):
    return f"{np.mean(x) * scale:.{digits}f} ± {np.std(x, ddof=1) * scale:.{digits}f}"


def results_table(df):
    rows = []
    for key, group, label in ROWS:
        row = dict(model=key, group=group, input=label)
        for p in ("within", "cross"):
            d = df[(df.model == key) & (df.protocol == p)]
            row[f"{p}_runs"] = len(d)
            row[f"{p}_acc"] = mean_sd(d.acc, 100, 1) if len(d) > 1 else ""
            row[f"{p}_f1"] = mean_sd(d.f1) if len(d) > 1 else ""
        rows.append(row)
    return pd.DataFrame(rows)


def compare(df, a, b, protocol, metric="f1", scale=1.0, digits=3):
    """Model a vs model b; for the cross-subject protocol also counts the folds in which a is better."""
    sel = lambda k: df[(df.model == k) & (df.protocol == protocol)]
    va, vb = sel(a)[metric].mean() * scale, sel(b)[metric].mean() * scale
    row = dict(protocol=protocol, metric=metric, model_a=a, value_a=round(va, digits), model_b=b,
               value_b=round(vb, digits), difference=round(va - vb, digits), a_better_in_folds="")
    if protocol == "cross":
        d = (sel(a).groupby("fold")[metric].mean() - sel(b).groupby("fold")[metric].mean()).dropna()
        row["a_better_in_folds"] = f"{int((d > 0).sum())} of {len(d)}"
    return row


def comparisons(df):
    singles = ["tel", "eeg_dm", "ppg_dm", "phys_dm"]   # single inputs without scenario channels or offsets
    best = max(singles, key=lambda k: df[(df.model == k) & (df.protocol == "within")].f1.mean())
    rows = [
        compare(df, "tel_ctx", "tel", "cross"),
        compare(df, "tel+physdm", "tel", "cross"),
        compare(df, "tel+physdm+video", "tel+physdm", "cross"),
        compare(df, "tel+physdm", best, "within"),
        compare(df, "ppg_dm", "ppg", "cross", "acc", 100, 1),
    ]
    late = df[(df.model == "tel+physdm") & (df.protocol == "cross")]
    rows.append(dict(protocol="cross", metric="f1", model_a="tel+physdm", value_a=round(late.f1.mean(), 3),
                     model_b="tel+physdm (late fusion)", value_b=round(late.late_f1.mean(), 3),
                     difference=round(late.f1.mean() - late.late_f1.mean(), 3), a_better_in_folds=
                     f"{int((late.f1 > late.late_f1).sum())} of {len(late)}"))
    return pd.DataFrame(rows)


def classwise(rs, model):
    runs = [r for r in rs if r["group"] == model and r["protocol"] == "cross"]
    y = np.concatenate([r["test_y"] for r in runs])
    p = np.concatenate([r["test_pred"] for r in runs])
    pr, rc, f1, n = precision_recall_fscore_support(y, p, labels=range(len(CLASSES)), zero_division=0)
    return pd.DataFrame(dict(class_=CLASSES, precision=pr.round(2), recall=rc.round(2), f1=f1.round(2),
                             windows=n)).rename(columns={"class_": "class"}), len(runs), len(y)


def figure(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"within": "#2A78D6", "cross": "#EB6834"}
    names = {"within": "Within-subject (seen drivers)", "cross": "Cross-subject (new drivers)"}
    fig, ax = plt.subplots(figsize=(5.2, 3.7))
    yb = np.arange(len(FIGURE_ROWS))
    h = 0.34
    for j, p in enumerate(("within", "cross")):
        mu = [df[(df.model == k) & (df.protocol == p)].f1.mean() for k, _ in FIGURE_ROWS]
        sd = [df[(df.model == k) & (df.protocol == p)].f1.std(ddof=1) for k, _ in FIGURE_ROWS]
        pos = yb + (j - 0.5) * h
        ax.barh(pos, mu, height=h, xerr=sd, color=colors[p], label=names[p],
                error_kw=dict(ecolor="#444444", elinewidth=0.8, capsize=2))
        for y, v, s in zip(pos, mu, sd):
            ax.text(v + s + 0.01, y, f"{v:.2f}", va="center", fontsize=7, color="#333333")
    ax.axvline(1 / 6, color="#777777", ls="--", lw=0.8)
    ax.text(1 / 6 + 0.01, len(FIGURE_ROWS) - 0.45, "chance (1/6)", fontsize=6.5, color="#555555", va="center")
    ax.set_yticks(yb)
    ax.set_yticklabels([lab for _, lab in FIGURE_ROWS], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Macro-F1 (mean ± SD)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", color="#DDDDDD", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=7)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(Path(path).with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def markdown(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return df.to_string(index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="output folder of train_benchmark.py")
    ap.add_argument("--out", default="tables", help="folder for the tables and the figure")
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rs, df = load_runs(a.run)

    t = results_table(df)
    t.to_csv(out / "table_results.csv", index=False)
    print("Six-class results (mean ± SD; within-subject over seeds, cross-subject over folds)\n")
    print(markdown(t[["group", "input", "within_acc", "within_f1", "cross_acc", "cross_f1"]]))

    c = comparisons(df)
    c.to_csv(out / "comparisons.csv", index=False)
    print("\nComparisons\n")
    print(markdown(c))

    cw, n_runs, n_win = classwise(rs, CLASSWISE_MODEL)
    cw.to_csv(out / "table_classwise.csv", index=False)
    print(f"\nPer-class results of {CLASSWISE_MODEL} on unseen drivers ({n_runs} folds pooled, {n_win} windows)\n")
    print(markdown(cw))

    if not a.no_figure:
        figure(df, out / "within_vs_cross.pdf")
        print(f"\nFigure: {out / 'within_vs_cross.pdf'}")


if __name__ == "__main__":
    main()
