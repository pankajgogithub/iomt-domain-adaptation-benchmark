from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_float(value):
    return float(value)


def consolidate_v2():
    old_path = ROOT / "results" / "q1_iomt_drift_ccra_v2_full" / "target_calibration_checkpoint.jsonl"
    new_path = ROOT / "results" / "q1_iomt_drift_ccra_v2_resume_44_51" / "results.csv"
    rows = []
    with old_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("model") == "drift_ccra_v2":
                rows.append(row)
    rows.extend(row for row in read_csv(new_path) if row.get("model") == "drift_ccra_v2")

    # The archived checkpoint contains byte-identical duplicate records for some
    # seed/fraction pairs.  Keep one record per pre-registered pair.
    unique = {}
    for row in rows:
        key = (int(row["seed"]), round(float(row["calibration_fraction"]), 6))
        unique[key] = row

    fields = [
        "seed", "calibration_fraction", "labeled_target_rows", "accuracy",
        "balanced_accuracy", "precision_macro", "recall_macro", "macro_f1",
        "mcc", "pr_auc", "stable_feature_count", "drifting_feature_count",
        "mean_target_gate_fraction", "target_anchor_rows",
    ]
    output_rows = []
    for (seed, fraction), row in sorted(unique.items()):
        output_rows.append({field: row.get(field, "") for field in fields})
    write_csv(OUT / "verified_v2_10seed.csv", output_rows, fields)

    metrics = ["macro_f1", "balanced_accuracy", "mcc", "pr_auc"]
    summary = []
    grouped = defaultdict(list)
    for row in output_rows:
        grouped[float(row["calibration_fraction"])].append(row)
    for fraction in sorted(grouped):
        group = grouped[fraction]
        item = {"calibration_fraction": fraction, "n": len(group)}
        for metric in metrics:
            values = [as_float(row[metric]) for row in group]
            mean = sum(values) / len(values)
            if len(values) > 1:
                sd = math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))
                half = 1.96 * sd / math.sqrt(len(values))
            else:
                sd, half = 0.0, 0.0
            item[f"{metric}_mean"] = mean
            item[f"{metric}_ci95_low"] = mean - half
            item[f"{metric}_ci95_high"] = mean + half
        summary.append(item)
    summary_fields = ["calibration_fraction", "n"] + [
        f"{metric}_{suffix}" for metric in metrics for suffix in ("mean", "ci95_low", "ci95_high")
    ]
    write_csv(OUT / "verified_v2_10seed_summary.csv", summary, summary_fields)
    return summary


def export_classical_assets():
    base = ROOT / "results" / "q1_iomt_full_da_matrix_cap10k_trees10_epochs5_10seeds"
    summary_rows = read_csv(base / "results_summary.csv")
    selected = [
        row for row in summary_rows
        if row["metric"] in {"macro_f1", "balanced_accuracy", "mcc", "pr_auc"}
        and row["domain"] in {"target_test_0.01", "target_test_0.05"}
    ]
    write_csv(OUT / "classical_matrix_summary.csv", selected, list(selected[0].keys()))

    pair_rows = read_csv(base / "target_calibration_pairwise_wilcoxon.csv")
    pair_selected = [
        row for row in pair_rows
        if row.get("left_model") == "drift_ccra"
        and row.get("right_model") == "random_forest"
        and row.get("metric") == "macro_f1"
    ]
    write_csv(OUT / "drift_vs_rf_paired_macro_f1.csv", pair_selected, list(pair_selected[0].keys()))

    raw = read_csv(base / "results.csv")
    baseline = []
    for fraction in (0.01, 0.05):
        for model in ("random_forest", "coral_rf", "mmd", "dann", "cdan", "drift_ccra"):
            values = [as_float(row["macro_f1"]) for row in raw
                      if row["model"] == model and abs(as_float(row["calibration_fraction"]) - fraction) < 1e-9]
            baseline.append({
                "model": model,
                "fraction": fraction,
                "n": len(values),
                "macro_f1_mean": sum(values) / len(values),
            })
    write_csv(OUT / "classical_baseline_macro_f1.csv", baseline, list(baseline[0].keys()))


def export_matched_neural_assets():
    """Export the completed, compute-matched neural benchmark separately.

    This run uses the optimized mini-batched target-anchor implementation and
    must not be merged with the archived full-anchor v2 label-budget curve.
    """
    base = ROOT / "results" / "q1_iomt_matched_neural_baselines_40epochs_10seeds_minibatch_anchor"
    summary_rows = read_csv(base / "results_summary.csv")
    selected = [
        row for row in summary_rows
        if row["metric"] in {"macro_f1", "balanced_accuracy", "mcc", "pr_auc"}
        and row["domain"] in {"target_test_0.01", "target_test_0.05"}
    ]
    write_csv(OUT / "matched_neural_summary.csv", selected, list(selected[0].keys()))

    pair_rows = read_csv(base / "target_calibration_pairwise_wilcoxon.csv")
    pair_selected = [row for row in pair_rows if row.get("metric") == "macro_f1"]
    write_csv(OUT / "matched_neural_pairwise_macro_f1.csv", pair_selected, list(pair_selected[0].keys()))

    raw = read_csv(base / "results.csv")
    grouped = defaultdict(list)
    for row in raw:
        grouped[(row["model"], float(row["calibration_fraction"]))].append(as_float(row["macro_f1"]))
    rows = []
    for (model, fraction), values in sorted(grouped.items()):
        mean = sum(values) / len(values)
        rows.append({
            "model": model,
            "fraction": fraction,
            "n": len(values),
            "macro_f1_mean": mean,
        })
    write_csv(OUT / "matched_neural_macro_f1.csv", rows, list(rows[0].keys()))


def fmt(value):
    return f"{float(value):.4f}"


def write_figures(v2_summary):
    v2 = {float(row["calibration_fraction"]): row for row in v2_summary}
    classical = {row["model"]: {} for row in (read_csv(OUT / "classical_baseline_macro_f1.csv"))}
    for row in read_csv(OUT / "classical_baseline_macro_f1.csv"):
        classical.setdefault(row["model"], {})[float(row["fraction"])] = float(row["macro_f1_mean"])
    paired = read_csv(OUT / "drift_vs_rf_paired_macro_f1.csv")
    matched = read_csv(OUT / "matched_neural_macro_f1.csv")

    (FIG / "fig_pipeline.tex").write_text(r"""\begin{tikzpicture}[scale=0.78, transform shape,
  node distance=6mm and 10mm,
  block/.style={draw, rounded corners, align=center, minimum height=8mm,
                minimum width=25mm, fill=blue!7},
  small/.style={draw, rounded corners, align=center, minimum height=8mm,
                minimum width=30mm, fill=green!8},
  arrow/.style={-Latex, thick}
]
\node[block] (input) {Harmonized 44-feature flow rows};
\node[block, right=of input] (route) {$R_v$ router\\stable / drifting};
\node[small, above right=of route] (stable) {Stable encoder\\$h_s$};
\node[small, below right=of route] (drift) {Drifting encoder\\residual MLP $R_\theta$};
\node[block, right=20mm of route] (fusion) {Fusion\\$f$};
\node[block, right=of fusion] (clf) {Classifier\\$g$};
\node[small, below=of clf] (gate) {Entropy gate\\$\mathbb{1}(H<\gamma)$};
\node[block, right=of clf] (disc) {Conditional\\domain loss};
\node[small, below=15mm of fusion] (anchor) {Target-label anchor\\$\mathcal{L}_{anchor}$};
\draw[arrow] (input) -- (route);
\draw[arrow] (route) -- (stable);
\draw[arrow] (route) -- (drift);
\draw[arrow] (stable) -- (fusion);
\draw[arrow] (drift) -- (fusion);
\draw[arrow] (fusion) -- (clf);
\draw[arrow] (clf) -- (disc);
\draw[arrow] (clf) -- (gate);
\draw[arrow] (gate) -| (disc);
\draw[arrow] (anchor) -- (fusion);
\end{tikzpicture}
""", encoding="utf-8")

    v2_coords = "\n".join(
        f"({(0 if fraction == 0 else fraction * 100):g},{float(v2[fraction]['macro_f1_mean']):.6f})"
        for fraction in (0, 0.001, 0.01, 0.05)
    )
    classical_coords = "\n".join(f"({fraction * 100:g},{classical['drift_ccra'][fraction]:.6f})" for fraction in (0.01, 0.05))
    rf_coords = "\n".join(f"({fraction * 100:g},{classical['random_forest'][fraction]:.6f})" for fraction in (0.01, 0.05))
    (FIG / "fig_macro_f1.tex").write_text(f"""\\begin{{tikzpicture}}
\\begin{{axis}}[
  width=\\linewidth, height=55mm, grid=major,
  xlabel={{Target calibration fraction (percent)}}, ylabel={{Macro-F1}},
  symbolic x coords={{0,0.1,1,5}}, xtick=data, ymin=0.2, ymax=1.0,
  legend style={{font=\\scriptsize, at={{(0.5,-0.25)}}, anchor=north, legend columns=1}},
  tick label style={{font=\\scriptsize}}, label style={{font=\\scriptsize}}
]
\\addplot+[very thick, mark=*] coordinates {{
{v2_coords}
}}; \\addlegendentry{{drift\\_ccra\\_v2 (40 epochs)}}
\\addplot+[dashed, mark=square*] coordinates {{
{classical_coords}
}}; \\addlegendentry{{drift\\_ccra (classical matrix)}}
\\addplot+[dotted, mark=triangle*] coordinates {{
{rf_coords}
}}; \\addlegendentry{{random forest}}
\\end{{axis}}
\\end{{tikzpicture}}
""", encoding="utf-8")

    names = "{RF,CORAL-RF,MMD,DANN,CDAN,DRIFT-CCRA}"
    model_order = [("random_forest", "RF"), ("coral_rf", "CORAL-RF"), ("mmd", "MMD"),
                   ("dann", "DANN"), ("cdan", "CDAN"), ("drift_ccra", "DRIFT-CCRA")]
    coords_1 = "\n".join(f"({label},{classical[model][0.01]:.6f})" for model, label in model_order)
    coords_5 = "\n".join(f"({label},{classical[model][0.05]:.6f})" for model, label in model_order)
    (FIG / "fig_baselines.tex").write_text(f"""\\begin{{tikzpicture}}
\\begin{{axis}}[
  ybar, bar width=5pt, width=\\linewidth, height=55mm, grid=major,
  ymin=0.84, ymax=0.98, ylabel={{Macro-F1}}, xlabel={{Model}},
  symbolic x coords={names}, xtick=data, x tick label style={{rotate=35,anchor=east,font=\\scriptsize}},
  legend style={{font=\\scriptsize, at={{(0.5,-0.35)}}, anchor=north, legend columns=2}},
  tick label style={{font=\\scriptsize}}, label style={{font=\\scriptsize}}
]
\\addplot coordinates {{
{coords_1}
}}; \\addlegendentry{{1\\% target labels}}
\\addplot coordinates {{
{coords_5}
}}; \\addlegendentry{{5\\% target labels}}
\\end{{axis}}
\\end{{tikzpicture}}
""", encoding="utf-8")

    diff_coords = []
    for row in sorted(paired, key=lambda row: float(row["domain"].split("_")[-1])):
        fraction = float(row["domain"].split("_")[-1]) * 100
        diff_coords.append(f"({fraction:g},{float(row['mean_difference']):.6f})")
    (FIG / "fig_paired_gain.tex").write_text(f"""\\begin{{tikzpicture}}
\\begin{{axis}}[
  width=\\linewidth, height=48mm, grid=major,
  xlabel={{Target calibration fraction (percent)}}, ylabel={{Paired Macro-F1 difference}},
  symbolic x coords={{1,5}}, xtick=data, ymin=0, ymax=0.007,
  ytick={{0,0.002,0.004,0.006}},
  tick label style={{font=\\scriptsize}}, label style={{font=\\scriptsize}}
]
\\addplot+[very thick, mark=*] coordinates {{
{chr(10).join(diff_coords)}
}};
\\end{{axis}}
\\end{{tikzpicture}}
""", encoding="utf-8")

    matched_values = defaultdict(dict)
    for row in matched:
        matched_values[row["model"]][float(row["fraction"])] = float(row["macro_f1_mean"])
    matched_order = [("mmd", "MMD"), ("dann", "DANN"), ("cdan", "CDAN"), ("drift_ccra_v2", "DRIFT-CCRA v2")]
    matched_coords_1 = "\n".join(
        f"({label},{matched_values[model][0.01]:.6f})" for model, label in matched_order
    )
    matched_coords_5 = "\n".join(
        f"({label},{matched_values[model][0.05]:.6f})" for model, label in matched_order
    )
    (FIG / "fig_matched_neural.tex").write_text(f"""\\begin{{tikzpicture}}
\\begin{{axis}}[
  ybar, bar width=7pt, width=\\linewidth, height=55mm, grid=major,
  ymin=0.86, ymax=0.94, ylabel={{Macro-F1}}, xlabel={{Model}},
  symbolic x coords={{MMD,DANN,CDAN,DRIFT-CCRA v2}}, xtick=data,
  x tick label style={{rotate=25,anchor=east,font=\\scriptsize}},
  legend style={{font=\\scriptsize, at={{(0.5,-0.30)}}, anchor=north, legend columns=2}},
  tick label style={{font=\\scriptsize}}, label style={{font=\\scriptsize}}
]
\\addplot coordinates {{
{matched_coords_1}
}}; \\addlegendentry{{1\\% target labels}}
\\addplot coordinates {{
{matched_coords_5}
}}; \\addlegendentry{{5\\% target labels}}
\\end{{axis}}
\\end{{tikzpicture}}
""", encoding="utf-8")

    metric_coords = {}
    for metric, label in (("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced accuracy"), ("mcc", "MCC")):
        metric_coords[metric] = "\n".join(
            f"({(0 if fraction == 0 else fraction * 100):g},{float(v2[fraction][metric + '_mean']):.6f})"
            for fraction in (0, 0.001, 0.01, 0.05)
        )
    (FIG / "fig_v2_metrics.tex").write_text(f"""\\begin{{tikzpicture}}
\\begin{{axis}}[
  width=\\linewidth, height=55mm, grid=major,
  xlabel={{Target calibration fraction (percent)}}, ylabel={{Mean metric}},
  symbolic x coords={{0,0.1,1,5}}, xtick=data, ymin=-0.2, ymax=1.05,
  legend style={{font=\\scriptsize, at={{(0.5,-0.25)}}, anchor=north, legend columns=1}},
  tick label style={{font=\\scriptsize}}, label style={{font=\\scriptsize}}
]
\\addplot+[mark=*] coordinates {{
{metric_coords['macro_f1']}
}}; \\addlegendentry{{Macro-F1}}
\\addplot+[mark=square*] coordinates {{
{metric_coords['balanced_accuracy']}
}}; \\addlegendentry{{Balanced accuracy}}
\\addplot+[mark=triangle*] coordinates {{
{metric_coords['mcc']}
}}; \\addlegendentry{{MCC}}
\\end{{axis}}
\\end{{tikzpicture}}
""", encoding="utf-8")


if __name__ == "__main__":
    v2_summary = consolidate_v2()
    export_classical_assets()
    export_matched_neural_assets()
    write_figures(v2_summary)
    print(f"Generated verified data and LaTeX figures in {OUT}")
