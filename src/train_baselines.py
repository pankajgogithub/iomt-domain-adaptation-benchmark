from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def ordered_split(frame, train_fraction, val_fraction):
    n = len(frame)
    train_end = int(n * train_fraction)
    val_end = train_end + int(n * val_fraction)
    return frame.iloc[:train_end], frame.iloc[train_end:val_end], frame.iloc[val_end:]


def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(np.clip(shifted, -50, 50))
    return exp / np.sum(exp, axis=1, keepdims=True)


def fit_logistic(x, y, classes, seed, epochs=250, learning_rate=0.05, l2=1e-4):
    rng = np.random.default_rng(seed)
    x_bias = np.column_stack([np.ones(len(x)), x])
    k = len(classes)
    weights = rng.normal(0, 0.01, size=(x_bias.shape[1], k))
    y_idx = np.array([np.where(classes == value)[0][0] for value in y])
    target = np.eye(k)[y_idx]
    for _ in range(epochs):
        probabilities = softmax(x_bias @ weights)
        gradient = (x_bias.T @ (probabilities - target)) / len(x_bias)
        gradient[1:] += l2 * weights[1:]
        weights -= learning_rate * gradient
    return weights


def predict_logistic(x, weights, classes):
    x_bias = np.column_stack([np.ones(len(x)), x])
    return classes[np.argmax(x_bias @ weights, axis=1)]


def predict_centroid(x_train, y_train, x_test, classes):
    centroids = np.vstack([x_train[y_train == value].mean(axis=0) for value in classes])
    distances = ((x_test[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return classes[np.argmin(distances, axis=1)]


def confusion(y_true, y_pred, classes):
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    index = {value: i for i, value in enumerate(classes)}
    for actual, predicted in zip(y_true, y_pred):
        matrix[index[actual], index[predicted]] += 1
    return matrix


def metrics(y_true, y_pred, classes):
    matrix = confusion(y_true, y_pred, classes)
    support = matrix.sum(axis=1)
    recalls = np.divide(np.diag(matrix), support, out=np.zeros(len(classes), dtype=float), where=support != 0)
    precisions = np.divide(np.diag(matrix), matrix.sum(axis=0), out=np.zeros(len(classes), dtype=float), where=matrix.sum(axis=0) != 0)
    f1 = np.divide(2 * precisions * recalls, precisions + recalls, out=np.zeros(len(classes), dtype=float), where=(precisions + recalls) != 0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1)),
        "class_support": {str(v): int(s) for v, s in zip(classes, support)},
        "class_precision": {str(v): float(s) for v, s in zip(classes, precisions)},
        "class_recall": {str(v): float(s) for v, s in zip(classes, recalls)},
        "class_f1": {str(v): float(s) for v, s in zip(classes, f1)},
        "confusion_matrix": matrix.tolist(),
    }


def prepare_features(frame, drop_columns, train_idx):
    feature_frame = frame.drop(columns=[c for c in drop_columns if c in frame.columns]).copy()
    feature_frame = feature_frame.apply(pd.to_numeric, errors="coerce")
    feature_frame = feature_frame.replace([np.inf, -np.inf], np.nan)
    medians = feature_frame.iloc[train_idx].median()
    feature_frame = feature_frame.fillna(medians).fillna(0.0)
    train_values = feature_frame.iloc[train_idx].to_numpy(dtype=float)
    mean = train_values.mean(axis=0)
    std = train_values.std(axis=0)
    std[std == 0] = 1.0
    scaled = (feature_frame.to_numpy(dtype=float) - mean) / std
    return scaled, {"medians": medians.to_dict(), "mean": mean.tolist(), "std": std.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = config_path.parent.parent
    data_path = (root / config["dataset"]["path"]).resolve()
    output_dir = (root / config["outputs"]["directory"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(data_path)
    order_column = config["dataset"].get("order_column")
    if order_column in frame.columns:
        frame[order_column] = pd.to_numeric(frame[order_column], errors="coerce")
        frame = frame.sort_values(order_column, kind="stable").reset_index(drop=True)

    train_frame, val_frame, test_frame = ordered_split(
        frame, config["split"]["train_fraction"], config["split"]["validation_fraction"]
    )
    train_idx, val_idx, test_idx = train_frame.index, val_frame.index, test_frame.index
    x, preprocessing = prepare_features(frame, config["features"]["drop_columns"], train_idx)
    results = {
        "dataset": config["dataset"]["name"],
        "split_strategy": config["split"]["strategy"],
        "split_sizes": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
        "excluded_columns": config["features"]["drop_columns"],
        "preprocessing": preprocessing,
        "limitations": [
            "The supplied WUSTL-EHMS CSV has no explicit event timestamp.",
            "The ordered-record split is not equivalent to verified chronological validation.",
            "These are lightweight single-dataset baselines, not the proposed cross-domain or edge system.",
        ],
        "runs": [],
    }

    label_specs = {"binary": config["dataset"]["binary_label"], "multiclass": config["dataset"]["multiclass_label"]}
    for task, label_column in label_specs.items():
        target = frame[label_column].astype(str).to_numpy()
        classes = np.array(sorted(set(target[train_idx]) | set(target[test_idx])))
        y_train, y_test = target[train_idx], target[test_idx]
        for seed in config["split"]["random_seeds"]:
            majority = classes[np.argmax([np.sum(y_train == value) for value in classes])]
            majority_pred = np.full(len(test_idx), majority, dtype=object)
            results["runs"].append({"task": task, "seed": seed, "model": "majority", "metrics": metrics(y_test, majority_pred, classes)})

            centroid_pred = predict_centroid(x[train_idx], y_train, x[test_idx], classes)
            results["runs"].append({"task": task, "seed": seed, "model": "nearest_centroid", "metrics": metrics(y_test, centroid_pred, classes)})

            weights = fit_logistic(x[train_idx], y_train, classes, seed)
            logistic_pred = predict_logistic(x[test_idx], weights, classes)
            results["runs"].append({"task": task, "seed": seed, "model": "logistic_regression_numpy", "metrics": metrics(y_test, logistic_pred, classes)})

    (output_dir / "baseline_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
