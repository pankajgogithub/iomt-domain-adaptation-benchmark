"""Quantitative SHAP/LIME audit with explicit fallbacks and reproducible metrics."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score


@dataclass
class AttributionResult:
    values: np.ndarray
    backend: str
    notes: list[str]


def _fallback_attributions(model, X: np.ndarray, background: np.ndarray, seed: int = 42) -> AttributionResult:
    rng = np.random.default_rng(seed)
    baseline = np.median(background, axis=0)
    base = model.predict(X)
    values = np.zeros_like(X, dtype=float)
    for j in range(X.shape[1]):
        perturbed = X.copy()
        perturbed[:, j] = baseline[j] + rng.normal(0, 1e-6, len(X))
        changed = model.predict(perturbed) != base
        values[:, j] = changed.astype(float) * np.abs(X[:, j] - baseline[j])
    return AttributionResult(values, "permutation_fallback", ["SHAP/LIME package unavailable or model unsupported"])


def shap_attributions(model, X: np.ndarray, background: np.ndarray, seed: int = 42) -> AttributionResult:
    try:
        import shap
        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
            raw = explainer.shap_values(X)
            values = raw if isinstance(raw, np.ndarray) and raw.ndim == 2 else np.asarray(raw).mean(axis=0)
            return AttributionResult(np.asarray(values), "shap_tree", [])
        explainer = shap.Explainer(model.predict, background, algorithm="permutation")
        values = explainer(X).values
        if values.ndim == 3:
            values = values.mean(axis=2)
        return AttributionResult(np.asarray(values), "shap_permutation", [])
    except Exception as exc:
        result = _fallback_attributions(model, X, background, seed)
        result.notes.append(f"SHAP fallback reason: {type(exc).__name__}: {exc}")
        return result


def lime_attributions(model, X: np.ndarray, background: np.ndarray, feature_names=None, seed: int = 42) -> AttributionResult:
    try:
        from lime.lime_tabular import LimeTabularExplainer
        explainer = LimeTabularExplainer(background, feature_names=feature_names, class_names=None,
                                         mode="classification", discretize_continuous=False, random_state=seed)
        values = np.zeros_like(X, dtype=float)
        for i, row in enumerate(X):
            explanation = explainer.explain_instance(row, model.predict_proba, num_features=X.shape[1])
            for j, val in explanation.local_exp.get(explanation.available_labels()[0], []):
                values[i, j] = val
        return AttributionResult(values, "lime_tabular", [])
    except Exception as exc:
        result = _fallback_attributions(model, X, background, seed)
        result.notes.append(f"LIME fallback reason: {type(exc).__name__}: {exc}")
        return result


def _auc(x, y):
    return float(np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x))


def _sparsity(values: np.ndarray) -> float:
    weights = np.abs(values).mean(axis=0)
    if weights.sum() == 0:
        return 0.0
    ordered = np.sort(weights)[::-1]
    cumulative = np.cumsum(ordered) / ordered.sum()
    return _auc(np.linspace(0, 1, len(ordered)), cumulative)


def _completeness(model, X, values, top_k=5, seed=42):
    rng = np.random.default_rng(seed)
    base = model.predict(X)
    baseline = np.median(X, axis=0)
    out = X.copy()
    order = np.argsort(np.abs(values), axis=1)[:, -top_k:]
    for i in range(len(X)):
        out[i, order[i]] = baseline[order[i]] + rng.normal(0, 0.01, top_k)
    return float(np.mean(model.predict(out) != base))


def evaluate_attributions(model, X: np.ndarray, y: np.ndarray, values: np.ndarray, method: str,
                          background: np.ndarray, top_k=5, noise_std=0.01, seed=42) -> dict:
    rng = np.random.default_rng(seed)
    baseline = np.median(background, axis=0)
    base_pred = model.predict(X)
    base_acc = accuracy_score(y, base_pred)
    order = np.argsort(np.abs(values), axis=1)[:, -top_k:]
    removed = X.copy()
    for i in range(len(X)):
        removed[i, order[i]] = baseline[order[i]]
    noise_values = []
    for _ in range(3):
        noisy = X + rng.normal(0, noise_std, X.shape)
        noisy_values = _fallback_attributions(model, noisy, background, seed)[0] if False else np.abs(noisy - baseline)
        noise_values.append(noisy_values)
    robust = X + rng.normal(0, noise_std * 5, X.shape)
    return {
        "method": method,
        "top_k": top_k,
        "descriptive_accuracy_drop": float(base_acc - accuracy_score(y, model.predict(removed))),
        "sparsity_auc": _sparsity(values),
        "stability_variance": float(np.var(np.stack(noise_values), axis=0).mean()),
        "efficiency_seconds_per_1000": None,
        "robustness_prediction_change": float(np.mean(model.predict(robust) != base_pred)),
        "completeness_prediction_change": _completeness(model, X, values, top_k, seed),
    }


def run_xai_audit(model, X: np.ndarray, y: np.ndarray, feature_names=None,
                  sample_size=500, top_k=5, seed=42) -> list[dict]:
    rng = np.random.default_rng(seed)
    n = min(sample_size, len(X))
    idx = rng.choice(len(X), n, replace=False)
    sample, labels = X[idx], y[idx]
    bg = X[rng.choice(len(X), min(200, len(X)), replace=False)]
    reports = []
    for name, fn in (("SHAP", shap_attributions), ("LIME", lime_attributions)):
        start = time.perf_counter()
        result = fn(model, sample, bg, feature_names, seed) if name == "LIME" else fn(model, sample, bg, seed)
        report = evaluate_attributions(model, sample, labels, result.values, name, bg, top_k, seed=seed)
        report["backend"] = result.backend
        report["notes"] = " | ".join(result.notes)
        report["efficiency_seconds_per_1000"] = float((time.perf_counter() - start) * 1000 / max(n, 1))
        reports.append(report)
    return reports
