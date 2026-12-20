"""Run the Q1 IoMT cross-domain, benchmark, and XAI experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef, precision_score,
                             recall_score)
from sklearn.preprocessing import MinMaxScaler

try:
    from scipy.stats import wilcoxon
except Exception:
    wilcoxon = None

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(items, **_):
        return items

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
except Exception:  # pragma: no cover
    plt = sns = None

try:
    from .data_loader import FEATURES, _fit_smote, load_domains, make_cross_domain_split, make_split, temporal_indices
    from .models import (CDANClassifier, CORALAdapterClassifier,
                         CostSensitiveGraphTransformer, DANNClassifier,
                         DriftCCRANeuralClassifier, DriftRoutedCCRAClassifier, FNNClassifier,
                         MMDAdapterClassifier, TORCH_AVAILABLE, build_baselines,
                         TDBMAClassifier, set_seed)
    from .xai_audit import run_xai_audit
except ImportError:  # direct execution from this directory
    from data_loader import FEATURES, _fit_smote, load_domains, make_cross_domain_split, make_split, temporal_indices
    from models import (CDANClassifier, CORALAdapterClassifier,
                        CostSensitiveGraphTransformer, DANNClassifier,
                        DriftCCRANeuralClassifier, DriftRoutedCCRAClassifier, FNNClassifier,
                        MMDAdapterClassifier, TORCH_AVAILABLE, build_baselines,
                        TDBMAClassifier, set_seed)
    from xai_audit import run_xai_audit


def metrics(y_true, y_pred, y_prob=None) -> dict:
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }
    if y_prob is not None:
        try:
            y_prob = np.asarray(y_prob)
            if y_prob.ndim == 2 and y_prob.shape[1] == 2:
                # Historical output key: this is Average Precision (AP), not
                # trapezoidal PR-AUC. Existing artifacts retain the key name.
                result["pr_auc"] = float(average_precision_score(y_true, y_prob[:, 1]))
            elif y_prob.ndim == 2 and y_prob.shape[1] > 2:
                classes = np.arange(y_prob.shape[1])
                truth = np.eye(len(classes), dtype=float)[np.asarray(y_true, dtype=int)]
                result["pr_auc"] = float(average_precision_score(truth, y_prob, average="macro"))
        except (ValueError, IndexError):
            result["pr_auc"] = np.nan
    return result


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    try:
        prob = model.predict_proba(X)
    except Exception:
        prob = None
    return metrics(y, pred, prob)


def fit_model(name, X, y, seed, epochs=40, X_val=None, y_val=None, classical_trees=100):
    if name == "fnn":
        model = FNNClassifier(X.shape[1], len(np.unique(y)), seed=seed, epochs=epochs)
    elif name == "cs_gta":
        model = CostSensitiveGraphTransformer(X.shape[1], len(np.unique(y)), seed=seed, epochs=epochs)
    else:
        model = build_baselines(seed, len(np.unique(y)), n_estimators=classical_trees)[name]
    if name in {"fnn", "cs_gta"}:
        model.fit(X, y, X_val=X_val, y_val=y_val)
    else:
        model.fit(X, y)
    return model


def experiment_cross_domain(source, target, seeds, out_rows, epochs, include_neural=True,
                            scaling_mode="source_minmax", classical_trees=100,
                            max_source_train_per_class=0):
    names = ["decision_tree", "random_forest", "xgboost"] + (["fnn"] if include_neural else [])
    source_scores, target_scores = {n: [] for n in names}, {n: [] for n in names}
    for seed in tqdm(seeds, desc="Experiment 1: cross-domain"):
        set_seed(seed)
        ssplit, tsplit = make_cross_domain_split(source, target, seed, scaling_mode, max_source_train_per_class)
        for name in source_scores:
            actual_name = name if name in build_baselines(seed, n_estimators=classical_trees) or name == "fnn" else "xgboost_fallback"
            model = fit_model(actual_name, ssplit.X_train, ssplit.y_train, seed, epochs,
                              ssplit.X_val, ssplit.y_val, classical_trees)
            sm = evaluate(model, ssplit.X_test, ssplit.y_test)
            tm = evaluate(model, tsplit.X_test, tsplit.y_test)
            source_scores[name].append(sm["macro_f1"]); target_scores[name].append(tm["macro_f1"])
            out_rows.extend([
                {"experiment": "cross_domain_shift", "seed": seed, "model": name, "domain": "source", **sm, "macro_f1_drop": 0.0},
                {"experiment": "cross_domain_shift", "seed": seed, "model": name, "domain": "target", **tm, "macro_f1_drop": sm["macro_f1"] - tm["macro_f1"]},
            ])
    for name in source_scores:
        p = None
        if wilcoxon is not None and len(source_scores[name]) >= 2:
            try:
                p = float(wilcoxon(source_scores[name], target_scores[name]).pvalue)
            except ValueError:
                # A one-seed smoke test or all-zero differences do not support
                # a valid paired Wilcoxon result.
                p = None
        out_rows.append({"experiment": "cross_domain_shift_summary", "seed": "42-51", "model": name,
                         "domain": "paired_test", "source_macro_f1_mean": np.mean(source_scores[name]),
                         "target_macro_f1_mean": np.mean(target_scores[name]), "macro_f1_drop_mean": np.mean(np.asarray(source_scores[name]) - np.asarray(target_scores[name])),
                         "wilcoxon_p": p, "alpha": 0.01})


def experiment_extension(source, target, seeds, out_rows, epochs, include_neural=True,
                         scaling_mode="source_minmax", classical_trees=100,
                         max_source_train_per_class=0):
    for seed in tqdm(seeds, desc="Experiment 2: 0.1% extension"):
        ssplit, tsplit = make_cross_domain_split(source, target, seed, scaling_mode, max_source_train_per_class)
        malicious = np.flatnonzero(tsplit.y_train == 1)
        take = max(1, int(len(malicious) * 0.001))
        rng = np.random.default_rng(seed); chosen = rng.choice(malicious, take, replace=False)
        X_aug = np.vstack([ssplit.X_train, tsplit.X_train[chosen]])
        y_aug = np.concatenate([ssplit.y_train, tsplit.y_train[chosen]])
        names = ["decision_tree", "random_forest", "xgboost"] + (["fnn"] if include_neural else [])
        for name in names:
            actual = name if name in build_baselines(seed, n_estimators=classical_trees) or name == "fnn" else "xgboost_fallback"
            baseline_model = fit_model(actual, ssplit.X_train, ssplit.y_train, seed, epochs,
                                       ssplit.X_val, ssplit.y_val, classical_trees)
            baseline_values = evaluate(baseline_model, tsplit.X_test, tsplit.y_test)
            out_rows.append({"experiment": "domain_extension_0.1pct", "phase": "baseline",
                             "seed": seed, "model": name, "injected_target_malicious_rows": 0,
                             **baseline_values})
            model = fit_model(actual, X_aug, y_aug, seed, epochs, ssplit.X_val, ssplit.y_val, classical_trees)
            values = evaluate(model, tsplit.X_test, tsplit.y_test)
            out_rows.append({"experiment": "domain_extension_0.1pct", "phase": "extension",
                             "seed": seed, "model": name,
                             "injected_target_malicious_rows": take, **values})


def _target_calibration_indices(y, fraction, seed):
    """Select a stratified target-training calibration sample; fraction 0 is true UDA."""
    y = np.asarray(y)
    if fraction <= 0:
        return np.asarray([], dtype=int)
    requested = max(2, int(len(y) * fraction))
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    if len(classes) < 2:
        return rng.choice(len(y), min(requested, len(y)), replace=False)
    per_class = max(1, requested // len(classes))
    selected = []
    for cls in classes:
        candidates = np.flatnonzero(y == cls)
        selected.extend(rng.choice(candidates, min(per_class, len(candidates)), replace=False))
    return np.asarray(selected, dtype=int)


def experiment_target_calibration(source, target, seeds, out_rows, epochs,
                                  fractions, include_neural=True,
                                  scaling_mode="source_minmax", classical_trees=100,
                                  max_source_train_per_class=0,
                                  selected_models=None, checkpoint_path=None,
                                  drift_v2_kwargs=None):
    """Evaluate target adaptation without touching target test rows.

    A zero fraction is reserved for genuine unsupervised adaptation. Non-zero
    fractions activate the labeled target anchor used by semi-supervised
    methods.
    """
    names = selected_models or ["decision_tree", "random_forest", "xgboost"]
    # An explicit model list is a controlled comparison; do not silently add
    # FNN to a requested T-DBMA/CDAN-only run.
    if selected_models is None and include_neural and "fnn" not in names:
        names = [*names, "fnn"]
    for seed in tqdm(seeds, desc="Experiment 2b: target calibration"):
        ssplit, tsplit = make_cross_domain_split(source, target, seed, scaling_mode, max_source_train_per_class)
        for fraction in fractions:
            chosen = _target_calibration_indices(tsplit.y_train, fraction, seed)
            X_aug = np.vstack([ssplit.X_train, tsplit.X_train[chosen]])
            y_aug = np.concatenate([ssplit.y_train, tsplit.y_train[chosen]])
            for name in names:
                if name == "drift_ccra":
                    model = DriftRoutedCCRAClassifier(seed=seed, n_estimators=classical_trees)
                    model.fit_adaptation(
                        ssplit.X_train, ssplit.y_train,
                        tsplit.X_train, tsplit.X_train[chosen], tsplit.y_train[chosen],
                    )
                elif name == "coral_rf":
                    model = CORALAdapterClassifier(seed=seed, n_estimators=classical_trees)
                    model.fit_adaptation(
                        ssplit.X_train, ssplit.y_train,
                        tsplit.X_train, tsplit.X_train[chosen], tsplit.y_train[chosen],
                    )
                elif name in {"mmd", "dann", "cdan"}:
                    adapter_class = {
                        "mmd": MMDAdapterClassifier,
                        "dann": DANNClassifier,
                        "cdan": CDANClassifier,
                    }[name]
                    model = adapter_class(seed=seed, epochs=epochs)
                    model.fit_adaptation(
                        ssplit.X_train, ssplit.y_train,
                        tsplit.X_train, tsplit.X_train[chosen], tsplit.y_train[chosen],
                    )
                elif name == "drift_ccra_v2":
                    model = DriftCCRANeuralClassifier(
                        seed=seed, epochs=epochs, **(drift_v2_kwargs or {})
                    )
                    model.fit_adaptation(
                        ssplit.X_train, ssplit.y_train,
                        tsplit.X_train, tsplit.X_train[chosen], tsplit.y_train[chosen],
                    )
                elif name.startswith("tdbma_"):
                    tdbma_options = {
                        "tdbma_source_only": {
                            "adaptation_weight": 0.0,
                            "use_target_anchor": False,
                            "use_boundary_gate": False,
                        },
                        "tdbma_margin_only": {
                            "adaptation_weight": 0.0,
                            "use_target_anchor": True,
                            "use_angular_margin": True,
                            "use_boundary_gate": False,
                        },
                        "tdbma_anchor_only": {
                            "adaptation_weight": 0.0,
                            "use_target_anchor": True,
                            "use_angular_margin": False,
                            "use_boundary_gate": False,
                        },
                        "tdbma_gate_only": {
                            "use_target_anchor": False,
                            "use_angular_margin": False,
                            "use_boundary_gate": True,
                        },
                        "tdbma_full": {},
                    }
                    if name not in tdbma_options:
                        raise ValueError(f"Unknown T-DBMA ablation: {name}")
                    model = TDBMAClassifier(seed=seed, epochs=epochs, **tdbma_options[name])
                    model.fit_adaptation(
                        ssplit.X_train, ssplit.y_train,
                        tsplit.X_train, tsplit.X_train[chosen], tsplit.y_train[chosen],
                    )
                else:
                    actual = name if name in build_baselines(seed, n_estimators=classical_trees) or name == "fnn" else "xgboost_fallback"
                    model = fit_model(actual, X_aug, y_aug, seed, epochs, ssplit.X_val, ssplit.y_val, classical_trees)
                values = evaluate(model, tsplit.X_test, tsplit.y_test)
                row = {
                    "experiment": "target_calibration",
                    "seed": seed,
                    "model": name,
                    "domain": f"target_test_{fraction:g}",
                    "calibration_fraction": fraction,
                    "labeled_target_rows": int(len(chosen)),
                    "scaling_mode": scaling_mode,
                    **values,
                }
                if name in {"drift_ccra_v2", "t_dbma"} or name.startswith("tdbma_"):
                    diagnostics = getattr(model, "routing_diagnostics_", {})
                    history = getattr(model, "history_", [])
                    row.update({
                        "stable_feature_count": diagnostics.get("stable_feature_count"),
                        "drifting_feature_count": diagnostics.get("drifting_feature_count"),
                        "mean_target_gate_fraction": float(np.mean([
                            item.get("target_confidence_gate_fraction",
                                     item.get("target_margin_gate_fraction", np.nan))
                            for item in history
                        ])) if history else np.nan,
                        "target_anchor_rows": diagnostics.get("target_calibration_rows", int(len(chosen))),
                        "architecture": diagnostics.get("architecture", name),
                    })
                out_rows.append(row)
                if checkpoint_path is not None:
                    with Path(checkpoint_path).open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(row, default=str) + "\n")


def experiment_target_benchmark(ciciomt, seeds, out_rows, output_dir, epochs, include_neural=True,
                               classical_trees=100):
    labels = ciciomt.coarse_labels.map({"Benign": "Benign", "DoS": "DoS", "DDoS": "DDoS", "Recon": "Recon", "MQTT": "MQTT", "Spoofing": "Spoofing"}).fillna("DoS")
    classes = ["Benign", "DoS", "DDoS", "Recon", "MQTT", "Spoofing"]
    mapping = {c: i for i, c in enumerate(classes)}
    y = labels.map(mapping).to_numpy(np.int64)
    X = ciciomt.frame.to_numpy(np.float32)
    train_idx, val_idx, test_idx = temporal_indices(ciciomt.groups, len(X))
    scaler = MinMaxScaler().fit(X[train_idx]); X = scaler.transform(X)
    Xtr_base, Xv, Xte = X[train_idx], X[val_idx], X[test_idx]
    ytr_base, yv, yte = y[train_idx], y[val_idx], y[test_idx]
    cm_accumulator = np.zeros((6, 6), dtype=float)
    for seed in tqdm(seeds, desc="Experiment 3: CICIoMT2024 benchmark"):
        names = ["random_forest", "xgboost"] + (["cs_gta"] if include_neural else [])
        Xtr, ytr, smote_method = _fit_smote(Xtr_base, ytr_base, seed)
        for name in names:
            actual = name if name != "xgboost" or "xgboost" in build_baselines(seed, n_estimators=classical_trees) else "xgboost_fallback"
            model = fit_model(actual, Xtr, ytr, seed, epochs, Xv, yv, classical_trees)
            pred = model.predict(Xte)
            values = evaluate(model, Xte, yte)
            out_rows.append({"experiment": "ciciomt2024_benchmark", "seed": seed, "model": name,
                             "domain": "CICIoMT2024", "smote": smote_method, **values})
            cm_accumulator += confusion_matrix(yte, pred, labels=list(range(6)))
    if plt is not None and sns is not None:
        plt.figure(figsize=(8, 7)); sns.heatmap(cm_accumulator, annot=True, fmt=".0f", cmap="Blues",
                                                   xticklabels=classes, yticklabels=classes)
        plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("CICIoMT2024 aggregated 6-class confusion matrix")
        plt.tight_layout(); plt.savefig(output_dir / "ciciomt2024_confusion_matrix_6x6.png", dpi=200); plt.close()


def experiment_xai(source, seeds, out_rows, output_dir, epochs):
    split = make_split(source, seeds[0], apply_smote=False)
    model = fit_model("random_forest", split.X_train, split.y_train, seeds[0], epochs)
    reports = run_xai_audit(model, split.X_test, split.y_test, FEATURES, sample_size=500, top_k=5, seed=seeds[0])
    for row in reports:
        row.update({"experiment": "xai_shap_lime", "model": "random_forest", "domain": source.name})
        out_rows.append(row)
    pd.DataFrame(reports).to_csv(output_dir / "xai_results.csv", index=False)


def _bootstrap_ci(values, seed=42, repetitions=2000):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, size=(repetitions, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def write_statistical_outputs(rows, output_dir):
    """Write seed-level summaries and paired/non-parametric test tables."""
    frame = pd.DataFrame(rows)
    metric_names = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "macro_f1", "mcc", "pr_auc"]
    summary = []
    analytical = frame[frame["experiment"].isin([
        "cross_domain_shift", "domain_extension_0.1pct", "target_calibration",
        "ciciomt2024_benchmark"
    ])]
    for keys, group in analytical.groupby(["experiment", "model", "domain"], dropna=False):
        experiment, model, domain = keys
        for metric in metric_names:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy()
            if len(values) == 0:
                continue
            low, high = _bootstrap_ci(values, seed=42)
            summary.append({"experiment": experiment, "model": model, "domain": domain,
                            "metric": metric, "n": len(values), "mean": float(values.mean()),
                            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                            "ci95_low": low, "ci95_high": high})
    pd.DataFrame(summary).to_csv(output_dir / "results_summary.csv", index=False)

    tests = []
    cross = analytical[analytical["experiment"] == "cross_domain_shift"]
    for model, group in cross.groupby("model"):
        pivot = group.pivot_table(index="seed", columns="domain", values="macro_f1", aggfunc="mean")
        if {"source", "target"}.issubset(pivot.columns) and len(pivot.dropna()) >= 2 and wilcoxon is not None:
            try:
                result = wilcoxon(pivot["source"], pivot["target"])
                tests.append({"comparison": "source_vs_target", "model": model,
                              "n_pairs": int(len(pivot.dropna())), "wilcoxon_p": float(result.pvalue)})
            except ValueError:
                pass
    extension = analytical[analytical["experiment"] == "domain_extension_0.1pct"]
    for model, group in extension.groupby("model"):
        # The extension experiment records both baseline and adapted phases.
        if "phase" not in group.columns:
            continue
        pivot = group.pivot_table(index="seed", columns="phase", values="macro_f1", aggfunc="mean")
        if {"baseline", "extension"}.issubset(pivot.columns) and len(pivot.dropna()) >= 2 and wilcoxon is not None:
            try:
                result = wilcoxon(pivot["baseline"], pivot["extension"])
                tests.append({"comparison": "baseline_vs_0.1pct_extension", "model": model,
                              "n_pairs": int(len(pivot.dropna())), "wilcoxon_p": float(result.pvalue)})
            except ValueError:
                pass
    pd.DataFrame(tests).to_csv(output_dir / "wilcoxon_p_values.csv", index=False)

    # Paired comparison for the proposed adaptation against the RF baseline.
    # Each seed uses the same split and calibration rows, so this is a paired
    # comparison rather than an independent-samples test.
    comparison_rows = []
    for domain in sorted(analytical.get("domain", pd.Series(dtype=str)).dropna().unique()):
        subset = analytical[
            (analytical["experiment"] == "target_calibration") &
            (analytical["domain"] == domain)
        ]
        pivot = subset.pivot_table(index="seed", columns="model", values=[
            "macro_f1", "balanced_accuracy", "mcc", "pr_auc"
        ], aggfunc="mean")
        available_models = set(pivot.columns.get_level_values(1))
        if "random_forest" not in available_models:
            continue
        for candidate in ["drift_ccra", "coral_rf"]:
            if candidate not in available_models:
                continue
            for metric in ["macro_f1", "balanced_accuracy", "mcc", "pr_auc"]:
                rf_values = pivot[(metric, "random_forest")].dropna()
                candidate_values = pivot[(metric, candidate)].reindex(rf_values.index).dropna()
                common = rf_values.index.intersection(candidate_values.index)
                if len(common) < 2:
                    continue
                differences = candidate_values.loc[common].to_numpy() - rf_values.loc[common].to_numpy()
                p_value = None
                if wilcoxon is not None:
                    try:
                        p_value = float(wilcoxon(differences).pvalue)
                    except ValueError:
                        pass
                low, high = _bootstrap_ci(differences, seed=42)
                comparison_rows.append({
                    "domain": domain,
                    "metric": metric,
                    "comparison": f"{candidate}_minus_random_forest",
                    "n_pairs": int(len(differences)),
                    "mean_difference": float(np.mean(differences)),
                    "ci95_low": low,
                    "ci95_high": high,
                    "improved_seeds": int(np.sum(differences > 0)),
                    "wilcoxon_p": p_value,
                })
    pd.DataFrame(comparison_rows).to_csv(output_dir / "drift_ccra_comparison.csv", index=False)

    # Complete paired comparison matrix for the target-adaptation study.
    # Every method is evaluated on the same seed, split, and target-label
    # budget, so these are paired tests rather than independent-sample tests.
    target = analytical[analytical["experiment"] == "target_calibration"]
    target_pairwise = []
    target_metrics = ["macro_f1", "balanced_accuracy", "mcc", "pr_auc"]
    if not target.empty:
        for (domain, calibration_fraction), subset in target.groupby(
                ["domain", "calibration_fraction"], dropna=False):
            pivot = subset.pivot_table(index="seed", columns="model", values=target_metrics,
                                       aggfunc="mean")
            models = sorted(set(pivot.columns.get_level_values(1)))
            for metric in target_metrics:
                for left_index, left_model in enumerate(models):
                    for right_model in models[left_index + 1:]:
                        if (metric, left_model) not in pivot.columns or (metric, right_model) not in pivot.columns:
                            continue
                        paired = pivot[[ (metric, left_model), (metric, right_model) ]].dropna()
                        if len(paired) < 2:
                            continue
                        differences = paired[(metric, left_model)].to_numpy() - paired[(metric, right_model)].to_numpy()
                        p_value = None
                        if wilcoxon is not None:
                            try:
                                p_value = float(wilcoxon(differences).pvalue)
                            except ValueError:
                                pass
                        low, high = _bootstrap_ci(differences, seed=42)
                        target_pairwise.append({
                            "domain": domain,
                            "calibration_fraction": float(calibration_fraction),
                            "metric": metric,
                            "comparison": f"{left_model}_minus_{right_model}",
                            "left_model": left_model,
                            "right_model": right_model,
                            "n_pairs": int(len(differences)),
                            "mean_difference": float(np.mean(differences)),
                            "ci95_low": low,
                            "ci95_high": high,
                            "left_improved_seeds": int(np.sum(differences > 0)),
                            "wilcoxon_p": p_value,
                        })
    pd.DataFrame(target_pairwise).to_csv(output_dir / "target_calibration_pairwise_wilcoxon.csv", index=False)

    # Omnibus Friedman tests across all available target-adaptation methods.
    target_friedman = []
    if wilcoxon is not None and not target.empty:
        try:
            from scipy.stats import friedmanchisquare
            for (domain, calibration_fraction), subset in target.groupby(
                    ["domain", "calibration_fraction"], dropna=False):
                pivot = subset.pivot_table(index="seed", columns="model", values="macro_f1",
                                           aggfunc="mean").dropna()
                if pivot.shape[0] >= 3 and pivot.shape[1] >= 3:
                    result = friedmanchisquare(*[pivot[column].to_numpy() for column in pivot.columns])
                    target_friedman.append({
                        "test": "friedman",
                        "domain": domain,
                        "calibration_fraction": float(calibration_fraction),
                        "metric": "macro_f1",
                        "n_seeds": int(pivot.shape[0]),
                        "models": ",".join(pivot.columns),
                        "statistic": float(result.statistic),
                        "p_value": float(result.pvalue),
                    })
        except Exception as exc:
            target_friedman.append({"test": "friedman", "status": "unavailable", "notes": str(exc)})
    pd.DataFrame(target_friedman).to_csv(output_dir / "target_calibration_friedman.csv", index=False)

    friedman_rows = []
    benchmark = analytical[analytical["experiment"] == "ciciomt2024_benchmark"]
    if wilcoxon is not None:
        try:
            from scipy.stats import friedmanchisquare
            pivot = benchmark.pivot_table(index="seed", columns="model", values="macro_f1", aggfunc="mean").dropna()
            if pivot.shape[0] >= 3 and pivot.shape[1] >= 3:
                result = friedmanchisquare(*[pivot[column].to_numpy() for column in pivot.columns])
                friedman_rows.append({"test": "friedman", "metric": "macro_f1", "n_seeds": pivot.shape[0],
                                      "models": ",".join(pivot.columns), "statistic": float(result.statistic),
                                      "p_value": float(result.pvalue)})
                try:
                    import scikit_posthocs as sp
                    p_matrix = sp.posthoc_nemenyi_friedman(pivot)
                    p_matrix.to_csv(output_dir / "nemenyi_p_values.csv")
                except Exception as exc:
                    friedman_rows.append({"test": "nemenyi", "status": "unavailable", "notes": str(exc)})
        except Exception as exc:
            friedman_rows.append({"test": "friedman", "status": "unavailable", "notes": str(exc)})
    pd.DataFrame(friedman_rows).to_csv(output_dir / "friedman_nemenyi.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir-ciciomt2024", default=None)
    parser.add_argument("--data-dir-uia-iot", default=None)
    parser.add_argument("--output", default="results/q1_iomt")
    parser.add_argument("--max-rows-per-file", type=int, default=0,
                        help="0 uses every row; set a positive value for a smoke test.")
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--window-stride", type=int, default=10,
                        help="10 prevents overlapping-window leakage; 1 is a sliding proxy.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seeds", default="42-51")
    parser.add_argument("--skip-xai", action="store_true")
    parser.add_argument("--skip-neural", action="store_true",
                        help="Skip FNN and CS-GTA when PyTorch is unavailable or for a baseline smoke test.")
    parser.add_argument("--cross-domain-scaling", choices=["source_minmax", "source_robust", "domain_quantile"],
                        default="source_minmax")
    parser.add_argument("--reverse-transfer", action="store_true",
                        help="Swap the source and target domains for a reverse-transfer robustness run.")
    parser.add_argument("--include-target-calibration", action="store_true",
                        help="Evaluate small stratified labeled target-training calibration sets.")
    parser.add_argument("--only-target-calibration", action="store_true",
                        help="Run only the target-calibration experiment after loading the domains.")
    parser.add_argument("--target-calibration-fractions", default="0.001,0.01,0.05")
    parser.add_argument("--classical-trees", type=int, default=100,
                        help="Number of trees for RF/XGBoost; use 30-50 for an exploratory full-corpus run.")
    parser.add_argument("--max-source-train-per-class", type=int, default=0,
                        help="Optional deterministic cap per source training class before SMOTE; 0 uses all rows.")
    parser.add_argument("--target-calibration-models", default="decision_tree,random_forest,xgboost",
                        help="Comma-separated models for target calibration robustness runs.")
    parser.add_argument("--drift-v2-ablation", choices=[
        "full", "no_router", "no_residual", "no_conditional_alignment",
        "no_entropy_gate", "no_target_anchor", "dag_frb"
    ], default="full", help="Disable one neural DRIFT-CCRA v2 component for an ablation run.")
    args = parser.parse_args()
    output_dir = Path(args.output); output_dir.mkdir(parents=True, exist_ok=True)
    if "-" in args.seeds:
        start, end = map(int, args.seeds.split("-", 1)); seeds = list(range(start, end + 1))
    else:
        seeds = [int(x) for x in args.seeds.split(",")]
    include_neural = TORCH_AVAILABLE and not args.skip_neural
    target_calibration_models = [value.strip() for value in args.target_calibration_models.split(",") if value.strip()]
    drift_v2_options = {
        "full": {},
        "no_router": {"use_router": False},
        "no_residual": {"use_residual": False},
        "no_conditional_alignment": {"use_conditional_alignment": False},
        "no_entropy_gate": {"use_entropy_gate": False},
        "no_target_anchor": {"use_target_anchor": False},
        "dag_frb": {"dynamic_anchor_routing": True},
    }[args.drift_v2_ablation]
    ciciomt, uia, metadata = load_domains(args.data_dir_ciciomt2024, args.data_dir_uia_iot,
                                           args.max_rows_per_file, args.window_size, args.window_stride, seeds[0])
    source_domain, target_domain = (ciciomt, uia) if args.reverse_transfer else (uia, ciciomt)
    metadata["pytorch_available"] = TORCH_AVAILABLE
    metadata["neural_models_included"] = include_neural
    metadata["cross_domain_scaling"] = args.cross_domain_scaling
    metadata["transfer_direction"] = "CICIoMT2024 -> UIA-IOT-IDS v2" if args.reverse_transfer else "UIA-IOT-IDS v2 -> CICIoMT2024"
    rows = []
    if args.only_target_calibration:
        fractions = [float(value) for value in args.target_calibration_fractions.split(",") if value.strip()]
        experiment_target_calibration(source_domain, target_domain, seeds, rows, args.epochs, fractions,
                                      include_neural, args.cross_domain_scaling, args.classical_trees,
                                      args.max_source_train_per_class, target_calibration_models,
                                      output_dir / "target_calibration_checkpoint.jsonl",
                                      drift_v2_options)
    else:
        experiment_cross_domain(source_domain, target_domain, seeds, rows, args.epochs, include_neural, args.cross_domain_scaling,
                                args.classical_trees, args.max_source_train_per_class)
        experiment_extension(source_domain, target_domain, seeds, rows, args.epochs, include_neural, args.cross_domain_scaling,
                             args.classical_trees, args.max_source_train_per_class)
        if args.include_target_calibration:
            fractions = [float(value) for value in args.target_calibration_fractions.split(",") if value.strip()]
            experiment_target_calibration(source_domain, target_domain, seeds, rows, args.epochs, fractions,
                                          include_neural, args.cross_domain_scaling, args.classical_trees,
                                          args.max_source_train_per_class, target_calibration_models,
                                          output_dir / "target_calibration_checkpoint.jsonl",
                                          drift_v2_options)
    if not args.only_target_calibration:
        experiment_target_benchmark(ciciomt, seeds, rows, output_dir, args.epochs, include_neural, args.classical_trees)
        if not args.skip_xai:
            experiment_xai(uia, seeds, rows, output_dir, args.epochs)
    write_statistical_outputs(rows, output_dir)
    pd.DataFrame(rows).to_csv(output_dir / "results.csv", index=False)
    (output_dir / "experiment_metadata.json").write_text(json.dumps({**metadata, "seeds": seeds, "args": vars(args)}, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"output": str(output_dir), "rows": len(rows), "seeds": seeds, "metadata": metadata}, indent=2, default=str))


if __name__ == "__main__":
    main()
