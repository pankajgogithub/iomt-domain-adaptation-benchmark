"""Leakage-aware loaders and feature alignment for the IoMT Q1 experiments.

The CICIoMT2024 release contains flow-level CSV records.  Consequently, the
``window_size`` option creates a documented row-window proxy; it does not
pretend that packet-level captures were reconstructed from flow CSVs.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer, RobustScaler

try:
    from imblearn.over_sampling import SMOTE
except Exception:  # pragma: no cover - optional dependency
    SMOTE = None


FEATURES = [
    "Header_Length", "Protocol_Type", "Duration", "Rate", "Srate", "Drate",
    "fwd_pkts_per_sec", "bwd_pkts_per_sec", "fin_flag_number", "syn_flag_number",
    "rst_flag_number", "psh_flag_number", "ack_flag_number", "ece_flag_number",
    "cwr_flag_number", "ack_count", "active_Max", "active_Min", "active_Mean",
    "active_Std", "idle_Max", "idle_Min", "idle_Mean", "idle_Std", "pkt_len_max",
    "pkt_len_min", "pkt_len_mean", "pkt_len_std", "pkt_len_var", "flow_pkts_per_sec",
    "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP",
    "ARP", "ICMP", "IPv", "LLC",
]

ALIASES = {
    "Protocol_Type": ["Protocol_Type", "Protocol Type"],
    "fwd_pkts_per_sec": ["fwd_pkts_per_sec", "fwd_packets_s"],
    "bwd_pkts_per_sec": ["bwd_pkts_per_sec", "bwd_packets_s"],
    "pkt_len_max": ["pkt_len_max", "Max", "fwd_packet_length_max"],
    "pkt_len_min": ["pkt_len_min", "Min", "fwd_packet_length_min"],
    "pkt_len_mean": ["pkt_len_mean", "AVG", "fwd_packet_length_mean"],
    "pkt_len_std": ["pkt_len_std", "Std", "fwd_packet_length_std"],
    "pkt_len_var": ["pkt_len_var", "Variance"],
    "flow_pkts_per_sec": ["flow_pkts_per_sec", "flow_packets_s", "Rate"],
}


# Full-domain transforms are expensive on the multi-million-row releases.
# Cache only within one process; the cache is never persisted or reused across
# experiments, and it contains features only (no labels or test decisions).
_CROSS_DOMAIN_SCALE_CACHE: dict[tuple[int, int, str], tuple[np.ndarray, np.ndarray]] = {}


@dataclass
class DomainData:
    name: str
    frame: pd.DataFrame
    labels: pd.Series
    coarse_labels: pd.Series
    groups: pd.Series | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class SplitData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    label_names: list[str]
    metadata: dict = field(default_factory=dict)


def _canonical_label(value: str) -> str:
    text = str(value).strip().lower()
    return "benign" if text in {"benign", "normal", "0", "legitimate"} else text


def coarse_ciciomt_label(value: str) -> str:
    """Map CICIoMT filenames/labels to six comparable classes."""
    text = str(value).lower()
    if "benign" in text:
        return "Benign"
    if "mqtt" in text:
        return "MQTT"
    if "spoof" in text or "arp" in text:
        return "Spoofing"
    if "recon" in text or "scan" in text or "sweep" in text or "vul" in text:
        return "Recon"
    if "ddos" in text:
        return "DDoS"
    if "dos" in text or "flood" in text:
        return "DoS"
    return "Attack"


def binary_label(label: str) -> int:
    return int(_canonical_label(label) != "benign")


def _synthetic_domain(name: str, rows: int = 1200, seed: int = 42) -> DomainData:
    rng = np.random.default_rng(seed)
    attack = rng.integers(0, 2, rows)
    frame = pd.DataFrame(rng.normal(size=(rows, len(FEATURES))), columns=FEATURES)
    frame["Rate"] += attack * 1.5
    labels = pd.Series(np.where(attack == 0, "benign", "synthetic_attack"), name="label")
    groups = pd.Series("synthetic", index=frame.index, name="group")
    return DomainData(name, frame, labels, labels.map(coarse_ciciomt_label), groups,
                      {"synthetic_fallback": True, "rows": rows})


def _read_csv(path: Path, max_rows: int = 0) -> pd.DataFrame:
    if max_rows and max_rows > 0:
        return pd.read_csv(path, nrows=max_rows, low_memory=False)
    return pd.read_csv(path, low_memory=False)


def _label_from_path(path: Path, frame: pd.DataFrame) -> pd.Series:
    for column in ("label", "Label", "class", "Class", "attack", "Attack"):
        if column in frame.columns:
            return frame[column].astype(str).map(_canonical_label)
    raw = path.stem.replace("_train", "").replace("_test", "")
    raw = re.sub(r"\.pcap(?:\.csv)?$", "", raw, flags=re.IGNORECASE)
    return pd.Series(_canonical_label(raw), index=frame.index, name="label")


def _load_files(paths: Iterable[Path], name: str, max_rows_per_file: int = 0) -> DomainData:
    frames, labels, coarse, groups = [], [], [], []
    files = list(paths)
    for path in files:
        part = _read_csv(path, max_rows_per_file)
        if part.empty:
            continue
        label = _label_from_path(path, part)
        frames.append(part)
        labels.append(label)
        coarse.append(pd.Series(coarse_ciciomt_label(path.stem), index=part.index))
        groups.append(pd.Series(path.name, index=part.index, name="group"))
    if not frames:
        return _synthetic_domain(name)
    frame = pd.concat(frames, ignore_index=True)
    label_series = pd.concat(labels, ignore_index=True).rename("label")
    coarse_series = pd.concat(coarse, ignore_index=True).rename("coarse_label")
    group_series = pd.concat(groups, ignore_index=True).rename("group")
    return DomainData(name, frame, label_series, coarse_series, group_series, {
        "synthetic_fallback": False, "files": len(files), "rows_before_windowing": len(frame),
    })


def _load_windowed_files(paths: Iterable[Path], name: str, max_rows_per_file: int,
                         window_size: int, stride: int) -> DomainData:
    """Read one file at a time and retain only aggregated windows.

    The raw releases are several gigabytes.  Loading every raw row into one
    concatenated frame before windowing is unnecessarily memory intensive and
    can stall a full experiment.  This keeps the same within-file,
    chronological, non-overlapping default semantics while bounding peak
    memory by the largest individual CSV.
    """
    blocks, labels, coarse, groups = [], [], [], []
    files = list(paths)
    raw_rows = 0
    step = max(1, stride)
    for path in files:
        part = _read_csv(path, max_rows_per_file)
        if part.empty:
            continue
        raw_rows += len(part)
        label = _label_from_path(path, part)
        usable = [c for c in FEATURES if c in part.columns]
        numeric = part[usable].apply(pd.to_numeric, errors="coerce")
        values = numeric.to_numpy(dtype=np.float32, na_value=np.nan)
        if window_size <= 1 or len(part) < window_size:
            aggregate = values
            window_labels = label.astype(str).to_numpy()
        elif step == window_size:
            count = len(part) // window_size
            usable_rows = count * window_size
            aggregate = np.nanmean(
                values[:usable_rows].reshape(count, window_size, len(usable)), axis=1
            ).astype(np.float32)
            label_values = label.astype(str).to_numpy()[:usable_rows].reshape(count, window_size)
            if np.all(label_values == label_values[:, :1]):
                window_labels = label_values[:, 0]
            else:
                window_labels = np.asarray([
                    pd.Series(row).mode().iloc[0] for row in label_values
                ], dtype=str)
        else:
            count = (len(part) - window_size) // step + 1
            aggregate = np.stack([
                np.nanmean(values[start:start + window_size], axis=0)
                for start in range(0, count * step, step)
            ]).astype(np.float32)
            window_labels = np.asarray([
                label.iloc[start:start + window_size].mode().iloc[0]
                for start in range(0, count * step, step)
            ], dtype=str)
        if len(aggregate) == 0:
            continue
        full = np.zeros((len(aggregate), len(FEATURES)), dtype=np.float32)
        feature_positions = [FEATURES.index(column) for column in usable]
        full[:, feature_positions] = aggregate
        blocks.append(full)
        labels.extend(window_labels.tolist())
        coarse.extend([coarse_ciciomt_label(path.stem)] * len(window_labels))
        groups.extend([path.name] * len(window_labels))
    if not blocks:
        return _synthetic_domain(name)
    frame = pd.DataFrame(np.vstack(blocks), columns=FEATURES)
    return DomainData(name, frame, pd.Series(labels, name="label"),
                      pd.Series(coarse, name="coarse_label"), pd.Series(groups, name="group"), {
                          "synthetic_fallback": False, "files": len(files),
                          "rows_before_windowing": raw_rows, "window_size": window_size,
                          "window_stride": stride,
                          "window_semantics": "within-file flow-row proxy, mean aggregation",
                      })


def discover_ciciomt(root: Path) -> tuple[list[Path], list[Path]]:
    csv_root = root / "WiFI_and_MQTT" / "attacks" / "csv"
    train = sorted((csv_root / "train").glob("*.csv"))
    test = sorted((csv_root / "test").glob("*.csv"))
    return train, test


def discover_uia(root: Path) -> list[Path]:
    original = root / "UIA_IOT_IDS_Plus_Training_Scripts" / "UIA_IOT_IDS" / "dataset" / "IDS_Dataset" / "Original"
    return sorted(original.rglob("*.csv")) if original.exists() else sorted(root.rglob("*.csv"))


def _window_domain(domain: DomainData, window_size: int, stride: int) -> DomainData:
    if window_size <= 1:
        return domain
    usable = [c for c in FEATURES if c in domain.frame.columns]
    rows, labels, coarse, groups = [], [], [], []
    source_groups = domain.groups if domain.groups is not None else pd.Series("all", index=domain.frame.index)
    for group_name, group_indices in source_groups.groupby(source_groups, sort=False).groups.items():
        positions = np.asarray(list(group_indices), dtype=int)
        for start in range(0, len(positions) - window_size + 1, max(1, stride)):
            window_positions = positions[start:start + window_size]
            block = domain.frame.iloc[window_positions]
            # Mean aggregation preserves the 44-feature interface and is explicit
            # about the fact that this is a flow-row window proxy.
            rows.append(block[usable].apply(pd.to_numeric, errors="coerce").mean())
            labels.append(domain.labels.iloc[window_positions].mode().iloc[0])
            coarse.append(domain.coarse_labels.iloc[window_positions].mode().iloc[0])
            groups.append(group_name)
    if not rows:
        return domain
    out = pd.DataFrame(rows).reset_index(drop=True)
    return DomainData(domain.name, out, pd.Series(labels, name="label"),
                      pd.Series(coarse, name="coarse_label"), pd.Series(groups, name="group"), {
                          **domain.metadata, "window_size": window_size, "window_stride": stride,
                          "window_semantics": "within-file flow-row proxy, mean aggregation",
                      })


def harmonize(domain: DomainData) -> DomainData:
    out = pd.DataFrame(index=domain.frame.index)
    missing = []
    for feature in FEATURES:
        candidates = ALIASES.get(feature, [feature])
        found = next((c for c in candidates if c in domain.frame.columns), None)
        if found is None:
            out[feature] = 0.0
            missing.append(feature)
        else:
            out[feature] = pd.to_numeric(domain.frame[found], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    return DomainData(domain.name, out, domain.labels.reset_index(drop=True),
                      domain.coarse_labels.reset_index(drop=True),
                      domain.groups.reset_index(drop=True) if domain.groups is not None else None, {
                          **domain.metadata, "missing_shared_features_filled_zero": missing,
                          "feature_count": len(FEATURES),
                      })


def load_domains(ciciomt_dir: str | Path | None = None, uia_dir: str | Path | None = None,
                 max_rows_per_file: int = 0, window_size: int = 10, window_stride: int = 10,
                 seed: int = 42) -> tuple[DomainData, DomainData, dict]:
    ciciomt_path = Path(ciciomt_dir or os.getenv("DATA_DIR_CICIOMT2024", ""))
    uia_path = Path(uia_dir or os.getenv("DATA_DIR_UIA_IOT", ""))
    c_train, c_test = discover_ciciomt(ciciomt_path) if ciciomt_path.exists() else ([], [])
    c_domain = (_load_windowed_files(c_train + c_test, "CICIoMT2024", max_rows_per_file,
                                     window_size, window_stride)
                if (c_train or c_test) else _synthetic_domain("CICIoMT2024", seed=seed))
    u_files = discover_uia(uia_path) if uia_path.exists() else []
    u_domain = (_load_windowed_files(u_files, "UIA-IOT-IDS-v2", max_rows_per_file,
                                     window_size, window_stride)
                if u_files else _synthetic_domain("UIA-IOT-IDS-v2", seed=seed + 1))
    c_domain = harmonize(c_domain)
    u_domain = harmonize(u_domain)
    metadata = {"ciciomt": c_domain.metadata, "uia": u_domain.metadata,
                "feature_names": FEATURES, "windowing_is_flow_row_proxy": True,
                "split_unit": "within-file chronological windows"}
    return c_domain, u_domain, metadata


def temporal_indices(groups: pd.Series | None, n: int, train=0.64, val=0.16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return non-overlapping chronological indices within each source file."""
    if groups is None:
        groups = pd.Series("all", index=np.arange(n))
    train_idx, val_idx, test_idx = [], [], []
    for _, group_positions in groups.groupby(groups, sort=False).groups.items():
        positions = np.asarray(list(group_positions), dtype=int)
        a, b = int(len(positions) * train), int(len(positions) * (train + val))
        if len(positions) >= 3:
            a = max(1, min(a, len(positions) - 2))
            b = max(a + 1, min(b, len(positions) - 1))
        train_idx.extend(positions[:a]); val_idx.extend(positions[a:b]); test_idx.extend(positions[b:])
    return (np.asarray(train_idx, dtype=int), np.asarray(val_idx, dtype=int),
            np.asarray(test_idx, dtype=int))


def temporal_split(frame: pd.DataFrame, labels: pd.Series, groups: pd.Series | None = None,
                   train=0.64, val=0.16) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_idx, val_idx, test_idx = temporal_indices(groups, len(frame), train, val)
    return (frame.iloc[train_idx].to_numpy(np.float32), labels.iloc[train_idx].to_numpy(),
            frame.iloc[val_idx].to_numpy(np.float32), labels.iloc[val_idx].to_numpy(),
            frame.iloc[test_idx].to_numpy(np.float32), labels.iloc[test_idx].to_numpy())


def _fit_smote(X: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, str]:
    if SMOTE is not None and len(np.unique(y)) > 1:
        try:
            X2, y2 = SMOTE(k_neighbors=5, random_state=seed).fit_resample(X, y)
            return X2.astype(np.float32), y2, "imblearn.SMOTE"
        except ValueError:
            pass
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    target = counts.max()
    pieces = [(X[y == c], np.full(target, c)) for c in classes]
    out_x = np.vstack([np.vstack([a, a[rng.integers(0, len(a), target - len(a))]]) if len(a) < target else a for a, _ in pieces])
    out_y = np.concatenate([b for _, b in pieces])
    return out_x.astype(np.float32), out_y, "random_oversample_fallback"


def _cap_per_class(X: np.ndarray, y: np.ndarray, max_per_class: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically cap each training class before optional SMOTE.

    This is a training-only compute/imbalance control. Validation and test rows
    are never passed here, and the seed is recorded by the experiment driver.
    """
    if not max_per_class or max_per_class <= 0:
        return X, y
    rng = np.random.default_rng(seed)
    selected = []
    for cls in np.unique(y):
        candidates = np.flatnonzero(y == cls)
        take = min(len(candidates), max_per_class)
        selected.append(np.sort(rng.choice(candidates, take, replace=False)))
    indices = np.sort(np.concatenate(selected))
    return X[indices], y[indices]


def make_split(domain: DomainData, seed: int = 42, apply_smote: bool = True) -> SplitData:
    y = domain.labels.astype(str).map(_canonical_label)
    classes = sorted(y.unique())
    mapping = {c: i for i, c in enumerate(classes)}
    yi = y.map(mapping).to_numpy(np.int64)
    Xtr, ytr, Xv, yv, Xte, yte = temporal_split(domain.frame, pd.Series(yi), domain.groups)
    scaler = MinMaxScaler().fit(Xtr)
    Xtr, Xv, Xte = scaler.transform(Xtr), scaler.transform(Xv), scaler.transform(Xte)
    smote_method = "disabled"
    if apply_smote:
        Xtr, ytr, smote_method = _fit_smote(Xtr, ytr, seed)
    return SplitData(Xtr, ytr, Xv, yv, Xte, yte, FEATURES, classes, {
        **domain.metadata, "scaling": "MinMax fit on train only", "smote": smote_method,
        "split": {"train": 0.64, "validation": 0.16, "test": 0.20,
                  "ordering": "within-file chronological order", "grouping": "source file"},
    })


def make_cross_domain_split(source: DomainData, target: DomainData, seed: int = 42,
                            scaling_mode: str = "source_minmax",
                            max_source_train_per_class: int = 0) -> tuple[SplitData, SplitData]:
    """Build binary source/target splits with an explicit scaling protocol.

    ``source_minmax`` is the strict source-only baseline.  ``source_robust``
    fits a robust scaler on source training rows only.  ``domain_quantile``
    fits separate unsupervised quantile maps on source and target training
    features; target labels remain unused, so this is a transductive
    distribution-alignment variant and must be reported separately.
    """
    ys = source.labels.map(binary_label).to_numpy(np.int64)
    yt = target.labels.map(binary_label).to_numpy(np.int64)
    Xs = source.frame.to_numpy(np.float32)
    Xt = target.frame.to_numpy(np.float32)
    s_train, s_val, s_test = temporal_indices(source.groups, len(Xs))
    t_train, t_val, t_test = temporal_indices(target.groups, len(Xt))
    cache_key = (id(source.frame), id(target.frame), scaling_mode)
    cached = _CROSS_DOMAIN_SCALE_CACHE.get(cache_key)
    if cached is not None:
        Xs, Xt = cached
    else:
        if scaling_mode == "source_robust":
            scaler = RobustScaler().fit(Xs[s_train])
            Xs = scaler.transform(Xs)
            Xt = scaler.transform(Xt)
        elif scaling_mode == "domain_quantile":
            source_scaler = QuantileTransformer(
                n_quantiles=min(1000, len(s_train)), output_distribution="normal",
                random_state=42,
            ).fit(Xs[s_train])
            target_scaler = QuantileTransformer(
                n_quantiles=min(1000, len(t_train)), output_distribution="normal",
                random_state=42,
            ).fit(Xt[t_train])
            Xs = source_scaler.transform(Xs)
            Xt = target_scaler.transform(Xt)
        elif scaling_mode == "source_minmax":
            scaler = MinMaxScaler().fit(Xs[s_train])
            Xs = scaler.transform(Xs)
            Xt = scaler.transform(Xt)
        else:
            raise ValueError(f"Unknown cross-domain scaling mode: {scaling_mode}")
        Xs = np.asarray(Xs, dtype=np.float32)
        Xt = np.asarray(Xt, dtype=np.float32)
        _CROSS_DOMAIN_SCALE_CACHE[cache_key] = (Xs, Xt)
    Xtr_base, ytr_base = _cap_per_class(Xs[s_train], ys[s_train], max_source_train_per_class, seed)
    Xtr, ytr = _fit_smote(Xtr_base, ytr_base, seed)[:2]
    source_split = SplitData(Xtr, ytr, Xs[s_val], ys[s_val], Xs[s_test], ys[s_test], FEATURES,
                             ["benign", "attack"], {"domain": "source", "split": "within-file chronological",
                                                        "scaling_mode": scaling_mode,
                                                        "max_source_train_per_class": max_source_train_per_class})
    target_split = SplitData(Xt[t_train], yt[t_train], Xt[t_val], yt[t_val], Xt[t_test], yt[t_test], FEATURES,
                             ["benign", "attack"], {"domain": "target", "split": "within-file chronological",
                                                        "scaling_mode": scaling_mode,
                                                        "max_source_train_per_class": max_source_train_per_class})
    return source_split, target_split
