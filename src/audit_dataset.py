from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    dataset_path = (config_path.parent.parent / config["dataset"]["path"]).resolve()
    output_dir = (config_path.parent.parent / config["outputs"]["directory"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(dataset_path)
    label_cols = [config["dataset"]["binary_label"], config["dataset"]["multiclass_label"]]
    audit = {
        "dataset": config["dataset"]["name"],
        "path": str(dataset_path),
        "source_url": config["dataset"].get("source_url"),
        "sha256": sha256(dataset_path),
        "bytes": dataset_path.stat().st_size,
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "column_names": list(frame.columns),
        "dtypes": {key: str(value) for key, value in frame.dtypes.items()},
        "missing_values": {key: int(value) for key, value in frame.isna().sum().items()},
        "duplicate_rows": int(frame.duplicated().sum()),
        "label_distributions": {},
        "unique_counts": {key: int(frame[key].nunique(dropna=False)) for key in frame.columns},
        "excluded_from_model_features": config["features"]["drop_columns"],
        "limitations": [
            "The dataset does not expose an explicit event timestamp in the supplied CSV.",
            "The ordered split is therefore not equivalent to verified chronological validation.",
            "Cross-domain generalization cannot be assessed until a generic-IoT source dataset is added.",
        ],
    }
    for column in label_cols:
        audit["label_distributions"][column] = {
            str(key): int(value) for key, value in frame[column].value_counts(dropna=False).items()
        }
    (output_dir / "dataset_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
