"""Baseline, CS-GTA, and DISFIDA model implementations."""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
except Exception:  # pragma: no cover - optional dependency
    torch = None
    nn = None
    F = None

TORCH_AVAILABLE = torch is not None

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def build_baselines(seed: int = 42, n_classes: int | None = None,
                    n_estimators: int = 100, n_jobs: int = -1) -> dict:
    """Build baselines with an objective compatible with the label cardinality."""
    models = {
        "decision_tree": DecisionTreeClassifier(max_depth=15, class_weight="balanced", random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced_subsample", random_state=seed, n_jobs=n_jobs),
    }
    if n_classes == 1:
        models["xgboost"] = DummyClassifier(strategy="most_frequent")
        return models
    try:
        from xgboost import XGBClassifier
        multiclass = n_classes is None or n_classes > 2
        params = {
            "n_estimators": n_estimators, "learning_rate": 0.1, "max_depth": 8,
            "subsample": 0.9, "colsample_bytree": 0.9,
            "random_state": seed, "n_jobs": 4,
            "objective": "multi:softprob" if multiclass else "binary:logistic",
            "eval_metric": "mlogloss" if multiclass else "logloss",
        }
        if multiclass and n_classes is not None:
            params["num_class"] = n_classes
        models["xgboost"] = XGBClassifier(**params)
    except Exception:
        models["xgboost"] = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=seed)
    return models


class DriftRoutedCCRAClassifier:
    """Drift-Routed, Class-Conditional Residual Adaptation for tabular IDS.

    The model keeps a source-trained feature space for low-drift variables and
    applies target-training-only mean correction to high-drift variables.  A
    small labeled target calibration set then estimates class-conditional
    residual prototypes.  At inference, the source classifier's confidence
    weights those residual corrections; target-test labels are never required.
    """

    def __init__(self, seed: int = 42, n_estimators: int = 30,
                 target_weight: float = 2.0, drift_temperature: float = 0.35,
                 residual_strength: float = 0.25, adaptation_weight: float = 0.25):
        self.seed = seed
        self.n_estimators = n_estimators
        self.target_weight = target_weight
        self.drift_temperature = drift_temperature
        self.residual_strength = residual_strength
        self.adaptation_weight = adaptation_weight
        self.classifier = None
        self.classes_ = np.asarray([0, 1], dtype=np.int64)

    def _route(self, X, domain: str):
        X = np.asarray(X, dtype=np.float32)
        z = (X - self.source_mean_) / self.source_scale_
        shift = (self.target_mean_ - self.source_mean_) / self.source_scale_
        if domain == "target":
            # Remove only the high-drift component of the target-training
            # shift. Stable features retain the source representation.
            aligned = z - shift * self.drift_gate_
            residual = ((X - self.target_mean_) / self.source_scale_) * self.drift_gate_
        else:
            aligned = z
            residual = ((X - self.source_mean_) / self.source_scale_) * self.drift_gate_
        # Preserve the unmodified source-scaled path. This makes adaptation
        # conservative: alignment can add transferable information without
        # destroying a feature that the source classifier already uses well.
        return np.concatenate([X, z, aligned, residual], axis=1).astype(np.float32)

    def _make_classifier(self):
        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            class_weight="balanced_subsample",
            random_state=self.seed,
            n_jobs=-1,
        )

    def fit_adaptation(self, X_source, y_source, X_target_unlabeled,
                       X_target_calibration, y_target_calibration):
        Xs = np.asarray(X_source, dtype=np.float32)
        ys = np.asarray(y_source, dtype=np.int64)
        Xt = np.asarray(X_target_unlabeled, dtype=np.float32)
        Xtc = np.asarray(X_target_calibration, dtype=np.float32)
        ytc = np.asarray(y_target_calibration, dtype=np.int64)
        if len(Xtc) == 0 or len(np.unique(ytc)) < 2:
            raise ValueError("DRIFT-CCRA requires both classes in target calibration")

        self.source_mean_ = np.nanmean(Xs, axis=0)
        self.target_mean_ = np.nanmean(Xt, axis=0)
        source_scale = np.nanstd(Xs, axis=0)
        target_scale = np.nanstd(Xt, axis=0)
        self.source_scale_ = np.maximum(source_scale, 1e-4).astype(np.float32)

        # Robust standardized mean discrepancy.  The sigmoid produces a soft
        # route rather than a brittle hard feature subset.
        pooled_scale = np.maximum((source_scale + target_scale) / 2.0, 1e-4)
        standardized_shift = np.abs(self.target_mean_ - self.source_mean_) / pooled_scale
        self.drift_score_ = np.clip(standardized_shift, 0.0, 8.0).astype(np.float32)
        self.drift_gate_ = (1.0 - np.exp(-self.drift_score_ / self.drift_temperature)).astype(np.float32)

        # Class-conditional residuals are estimated only from labeled target
        # calibration rows and are applied softly using prediction confidence.
        source_prototypes = []
        target_prototypes = []
        for cls in self.classes_:
            source_prototypes.append(np.mean(Xs[ys == cls], axis=0))
            target_prototypes.append(np.mean(Xtc[ytc == cls], axis=0))
        self.source_prototypes_ = np.asarray(source_prototypes, dtype=np.float32)
        self.target_prototypes_ = np.asarray(target_prototypes, dtype=np.float32)
        self.residual_prototypes_ = (
            (self.target_prototypes_ - self.source_prototypes_) * self.drift_gate_
        ).astype(np.float32)

        # Preserve the validated source-feature path. The adaptation is a
        # residual correction layered on top of this classifier, rather than a
        # replacement representation that can erase discriminative features.
        X_fit = np.vstack([Xs, Xtc]).astype(np.float32)
        y_fit = np.concatenate([ys, ytc]).astype(np.int64)
        weights = np.concatenate([
            np.ones(len(ys), dtype=np.float32),
            np.full(len(ytc), self.target_weight, dtype=np.float32),
        ])
        self.classifier = self._make_classifier()
        self.classifier.fit(X_fit, y_fit, sample_weight=weights)
        self.classes_ = np.asarray(self.classifier.classes_)
        return self

    def fit(self, X, y, X_target_unlabeled=None, X_target_calibration=None,
            y_target_calibration=None):
        """Scikit-compatible fit; adaptation requires target training arrays."""
        Xt = X if X_target_unlabeled is None else X_target_unlabeled
        Xtc = X if X_target_calibration is None else X_target_calibration
        ytc = y if y_target_calibration is None else y_target_calibration
        return self.fit_adaptation(X, y, Xt, Xtc, ytc)

    def predict_proba(self, X):
        if self.classifier is None:
            raise RuntimeError("DRIFT-CCRA must be fitted before prediction")
        X = np.asarray(X, dtype=np.float32)
        pilot = self.classifier.predict_proba(X)
        # Entropy/confidence gate: uncertain predictions receive less
        # class-conditional correction and therefore less negative transfer.
        confidence = np.max(pilot, axis=1, keepdims=True)
        correction = pilot @ self.residual_prototypes_
        corrected = X - self.residual_strength * correction * confidence
        adapted = self.classifier.predict_proba(corrected)
        return ((1.0 - self.adaptation_weight) * pilot +
                self.adaptation_weight * adapted)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class CORALAdapterClassifier:
    """Classical CORAL target-to-source covariance alignment baseline."""

    def __init__(self, seed: int = 42, n_estimators: int = 30,
                 target_weight: float = 2.0, regularization: float = 1e-3):
        self.seed = seed
        self.n_estimators = n_estimators
        self.target_weight = target_weight
        self.regularization = regularization
        self.classifier = None

    @staticmethod
    def _matrix_power(matrix, exponent):
        values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
        values = np.maximum(values, 1e-6) ** exponent
        return (vectors * values) @ vectors.T

    def _align_target(self, X):
        return ((np.asarray(X, dtype=np.float32) - self.target_mean_) @ self.coral_map_ +
                self.source_mean_).astype(np.float32)

    def fit_adaptation(self, X_source, y_source, X_target_unlabeled,
                       X_target_calibration, y_target_calibration):
        Xs = np.asarray(X_source, dtype=np.float32)
        ys = np.asarray(y_source, dtype=np.int64)
        Xt = np.asarray(X_target_unlabeled, dtype=np.float32)
        Xtc = np.asarray(X_target_calibration, dtype=np.float32)
        ytc = np.asarray(y_target_calibration, dtype=np.int64)
        self.source_mean_ = np.mean(Xs, axis=0)
        self.target_mean_ = np.mean(Xt, axis=0)
        source_cov = np.cov(Xs, rowvar=False) + self.regularization * np.eye(Xs.shape[1])
        target_cov = np.cov(Xt, rowvar=False) + self.regularization * np.eye(Xt.shape[1])
        source_sqrt = self._matrix_power(source_cov, 0.5)
        target_inv_sqrt = self._matrix_power(target_cov, -0.5)
        self.coral_map_ = (target_inv_sqrt @ source_sqrt).astype(np.float32)
        Xtc_aligned = self._align_target(Xtc)
        X_fit = np.vstack([Xs, Xtc_aligned]).astype(np.float32)
        y_fit = np.concatenate([ys, ytc]).astype(np.int64)
        weights = np.concatenate([
            np.ones(len(ys), dtype=np.float32),
            np.full(len(ytc), self.target_weight, dtype=np.float32),
        ])
        self.classifier = RandomForestClassifier(
            n_estimators=self.n_estimators,
            class_weight="balanced_subsample",
            random_state=self.seed,
            n_jobs=-1,
        )
        self.classifier.fit(X_fit, y_fit, sample_weight=weights)
        self.classes_ = np.asarray(self.classifier.classes_)
        return self

    def predict_proba(self, X):
        if self.classifier is None:
            raise RuntimeError("CORAL adapter must be fitted before prediction")
        return self.classifier.predict_proba(self._align_target(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class FNNClassifier:
    """Three-layer 44-feature FNN with a scikit-like interface."""
    def __init__(self, n_features: int = 44, n_classes: int = 2, seed: int = 42,
                 epochs: int = 40, batch_size: int = 256, lr: float = 1e-3,
                 patience: int = 6):
        self.n_features, self.n_classes, self.seed = n_features, n_classes, seed
        self.epochs, self.batch_size, self.lr, self.patience = epochs, batch_size, lr, patience
        self.device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
        self.model = None

    def _build(self):
        if torch is None:
            raise RuntimeError("PyTorch is required for FNNClassifier")
        self.model = nn.Sequential(nn.Linear(self.n_features, 128), nn.ReLU(), nn.Dropout(0.2),
                                   nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
                                   nn.Linear(64, self.n_classes)).to(self.device)

    def fit(self, X, y, class_weight=None, X_val=None, y_val=None):
        set_seed(self.seed)
        self._build()
        X = torch.tensor(np.asarray(X), dtype=torch.float32)
        y = torch.tensor(np.asarray(y), dtype=torch.long)
        weights = None if class_weight is None else torch.tensor(class_weight, dtype=torch.float32, device=self.device)
        loader = DataLoader(TensorDataset(X, y), batch_size=self.batch_size, shuffle=True)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        X_val_t = None if X_val is None else torch.tensor(np.asarray(X_val), dtype=torch.float32, device=self.device)
        y_val_t = None if y_val is None else torch.tensor(np.asarray(y_val), dtype=torch.long, device=self.device)
        best_loss, best_state, bad_epochs = float("inf"), None, 0
        self.model.train()
        self.epochs_run = 0
        for epoch in range(self.epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad(set_to_none=True)
                loss_fn(self.model(xb), yb).backward()
                opt.step()
            self.model.eval()
            with torch.no_grad():
                monitor = loss_fn(self.model(X_val_t), y_val_t) if X_val_t is not None else loss_fn(
                    self.model(X.to(self.device)), y.to(self.device))
                monitor_value = float(monitor.detach().cpu())
            self.model.train()
            self.epochs_run = epoch + 1
            if monitor_value < best_loss - 1e-4:
                best_loss, bad_epochs = monitor_value, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.tensor(np.asarray(X), dtype=torch.float32, device=self.device))
            return torch.softmax(logits, dim=1).cpu().numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


if torch is not None:
    class _GradientReversal(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, coefficient):
            ctx.coefficient = coefficient
            return value.view_as(value)

        @staticmethod
        def backward(ctx, gradient):
            return -ctx.coefficient * gradient, None


    class _AdaptationMLP(nn.Module):
        def __init__(self, n_features=44, n_classes=2):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(n_features, 128), nn.ReLU(), nn.Dropout(0.15),
                nn.Linear(128, 64), nn.ReLU(),
            )
            self.classifier = nn.Linear(64, n_classes)

        def forward(self, x):
            features = self.encoder(x)
            return features, self.classifier(features)


    class _DomainDiscriminator(nn.Module):
        def __init__(self, n_features):
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(n_features, 64), nn.ReLU(), nn.Dropout(0.15),
                nn.Linear(64, 1),
            )

        def forward(self, x):
            return self.network(x).squeeze(1)


    class _NeuralDomainAdapter:
        """Shared implementation for MMD, DANN, and CDAN baselines."""

        adaptation_kind = "mmd"

        def __init__(self, seed=42, epochs=20, batch_size=256, lr=1e-3,
                     target_weight=2.0, adaptation_weight=0.5,
                     max_adaptation_rows=20000):
            self.seed = seed
            self.epochs = epochs
            self.batch_size = batch_size
            self.lr = lr
            self.target_weight = target_weight
            self.adaptation_weight = adaptation_weight
            self.max_adaptation_rows = max_adaptation_rows
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = None
            self.domain_discriminator = None

        def _sample_rows(self, X, y=None):
            X = np.asarray(X, dtype=np.float32)
            if len(X) <= self.max_adaptation_rows:
                return X, None if y is None else np.asarray(y, dtype=np.int64)
            rng = np.random.default_rng(self.seed)
            indices = rng.choice(len(X), self.max_adaptation_rows, replace=False)
            return X[indices], None if y is None else np.asarray(y, dtype=np.int64)[indices]

        @staticmethod
        def _mmd_rbf(source_features, target_features):
            """Multi-scale Gaussian-kernel MMD used by the MMD baseline.

            This follows the reference implementation's multi-kernel design
            while using a bounded batch to keep the full-corpus run tractable.
            """
            count = min(len(source_features), len(target_features), 128)
            source_features = source_features[:count]
            target_features = target_features[:count]
            total = torch.cat([source_features, target_features], dim=0)
            distances = torch.cdist(total, total).pow(2)
            n_total = distances.shape[0]
            off_diagonal = ~torch.eye(n_total, dtype=torch.bool, device=distances.device)
            bandwidth = distances[off_diagonal].detach().mean().clamp_min(1e-4)
            kernel_mul, kernel_num = 2.0, 5
            bandwidth = bandwidth / (kernel_mul ** (kernel_num // 2))
            kernels = sum(
                torch.exp(-distances / (bandwidth * (kernel_mul ** index)))
                for index in range(kernel_num)
            )
            k_ss = kernels[:count, :count]
            k_tt = kernels[count:, count:]
            k_st = kernels[:count, count:]
            k_ts = kernels[count:, :count]
            return k_ss.mean() + k_tt.mean() - k_st.mean() - k_ts.mean()

        @staticmethod
        def _conditional_features(features, probabilities):
            return torch.bmm(probabilities.unsqueeze(2), features.unsqueeze(1)).flatten(1)

        def _domain_features(self, features, probabilities):
            if self.adaptation_kind == "cdan":
                return self._conditional_features(features, probabilities)
            return features

        def fit_adaptation(self, X_source, y_source, X_target_unlabeled,
                           X_target_calibration, y_target_calibration):
            set_seed(self.seed)
            Xs, ys = self._sample_rows(X_source, y_source)
            Xt, _ = self._sample_rows(X_target_unlabeled)
            Xtc = (np.empty((0, Xs.shape[1]), dtype=np.float32)
                   if X_target_calibration is None else np.asarray(X_target_calibration, dtype=np.float32))
            ytc = (np.empty(0, dtype=np.int64)
                   if y_target_calibration is None else np.asarray(y_target_calibration, dtype=np.int64))
            self.model = _AdaptationMLP(Xs.shape[1], 2).to(self.device)
            domain_size = 128 if self.adaptation_kind == "cdan" else 64
            if self.adaptation_kind in {"dann", "cdan"}:
                self.domain_discriminator = _DomainDiscriminator(domain_size).to(self.device)
                parameters = list(self.model.parameters()) + list(self.domain_discriminator.parameters())
            else:
                parameters = list(self.model.parameters())
            optimizer = torch.optim.Adam(parameters, lr=self.lr, weight_decay=1e-5)
            source_x = torch.tensor(Xs, dtype=torch.float32, device=self.device)
            source_y = torch.tensor(ys, dtype=torch.long, device=self.device)
            target_x = torch.tensor(Xt, dtype=torch.float32, device=self.device)
            calibration_x = torch.tensor(Xtc, dtype=torch.float32, device=self.device)
            calibration_y = torch.tensor(ytc, dtype=torch.long, device=self.device)
            has_calibration = len(calibration_y) > 0
            source_steps = max(1, int(np.ceil(len(source_x) / self.batch_size)))
            target_steps = max(1, int(np.ceil(len(target_x) / self.batch_size)))
            calibration_steps = max(1, int(np.ceil(len(calibration_x) / self.batch_size))) if has_calibration else 0
            steps = max(source_steps, target_steps, calibration_steps)
            classification_loss = nn.CrossEntropyLoss()
            domain_loss = nn.BCEWithLogitsLoss()
            self.model.train()
            if self.domain_discriminator is not None:
                self.domain_discriminator.train()
            for epoch in range(self.epochs):
                source_order = torch.randperm(len(source_x), device=self.device)
                target_order = torch.randperm(len(target_x), device=self.device)
                progress = epoch / max(1, self.epochs - 1)
                grl_coefficient = 2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0
                for step in range(steps):
                    source_indices = source_order[(step * self.batch_size) % len(source_x):
                                                  ((step + 1) * self.batch_size) % len(source_x)]
                    target_indices = target_order[(step * self.batch_size) % len(target_x):
                                                  ((step + 1) * self.batch_size) % len(target_x)]
                    if len(source_indices) == 0:
                        source_indices = source_order[:self.batch_size]
                    if len(target_indices) == 0:
                        target_indices = target_order[:self.batch_size]
                    xs_batch, ys_batch = source_x[source_indices], source_y[source_indices]
                    xt_batch = target_x[target_indices]
                    fs, logits_s = self.model(xs_batch)
                    ft, logits_t = self.model(xt_batch)
                    loss = classification_loss(logits_s, ys_batch)
                    if has_calibration:
                        calibration_indices = (torch.arange(self.batch_size, device=self.device)
                                               + step * self.batch_size) % len(calibration_x)
                        calibration_logits = self.model(calibration_x[calibration_indices])[1]
                        loss = loss + self.target_weight * classification_loss(
                            calibration_logits, calibration_y[calibration_indices]
                        )
                    if self.adaptation_kind == "mmd":
                        loss = loss + self.adaptation_weight * self._mmd_rbf(fs, ft)
                    else:
                        probabilities_s = torch.softmax(logits_s, dim=1)
                        probabilities_t = torch.softmax(logits_t, dim=1)
                        domain_source = self._domain_features(fs, probabilities_s)
                        domain_target = self._domain_features(ft, probabilities_t)
                        domain_features = torch.cat([domain_source, domain_target], dim=0)
                        domain_features = _GradientReversal.apply(domain_features, grl_coefficient)
                        domain_labels = torch.cat([
                            torch.zeros(len(domain_source), device=self.device),
                            torch.ones(len(domain_target), device=self.device),
                        ])
                        loss = loss + self.adaptation_weight * domain_loss(
                            self.domain_discriminator(domain_features), domain_labels
                        )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(parameters, 5.0)
                    optimizer.step()
            self.classes_ = np.asarray([0, 1], dtype=np.int64)
            self.model.eval()
            if self.domain_discriminator is not None:
                self.domain_discriminator.eval()
            return self

        def fit(self, X, y, X_target_unlabeled=None, X_target_calibration=None,
                y_target_calibration=None):
            Xt = X if X_target_unlabeled is None else X_target_unlabeled
            Xtc = (np.empty((0, np.asarray(X).shape[1]), dtype=np.float32)
                   if X_target_calibration is None else X_target_calibration)
            ytc = (np.empty(0, dtype=np.int64)
                   if y_target_calibration is None else y_target_calibration)
            return self.fit_adaptation(X, y, Xt, Xtc, ytc)

        def predict_proba(self, X):
            if self.model is None:
                raise RuntimeError("Domain adapter must be fitted before prediction")
            with torch.no_grad():
                tensor = torch.tensor(np.asarray(X), dtype=torch.float32, device=self.device)
                return torch.softmax(self.model(tensor)[1], dim=1).cpu().numpy()

        def predict(self, X):
            return self.predict_proba(X).argmax(axis=1)


    class MMDAdapterClassifier(_NeuralDomainAdapter):
        adaptation_kind = "mmd"


    class DANNClassifier(_NeuralDomainAdapter):
        adaptation_kind = "dann"


    class CDANClassifier(_NeuralDomainAdapter):
        adaptation_kind = "cdan"


    class _TDBMANet(nn.Module):
        """MLP with a normalized classifier for angular-margin supervision."""

        def __init__(self, n_features, n_classes):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(n_features, 128), nn.ReLU(), nn.Dropout(0.15),
                nn.Linear(128, 64), nn.ReLU(),
            )
            self.classifier_weight = nn.Parameter(torch.empty(n_classes, 64))
            nn.init.xavier_uniform_(self.classifier_weight)

        def cosine_logits(self, features):
            normalized_features = F.normalize(features, dim=1)
            normalized_weight = F.normalize(self.classifier_weight, dim=1)
            return normalized_features @ normalized_weight.t()

        def forward(self, x):
            features = self.encoder(x)
            return features, self.cosine_logits(features) * 16.0

        def margin_logits(self, features, labels, scale=16.0, margin=0.30):
            cosine = self.cosine_logits(features).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
            sine = torch.sqrt((1.0 - cosine.pow(2)).clamp_min(1e-7))
            phi = cosine * np.cos(margin) - sine * np.sin(margin)
            one_hot = torch.zeros_like(cosine).scatter_(1, labels.unsqueeze(1), 1.0)
            return scale * (one_hot * phi + (1.0 - one_hot) * cosine)


    class TDBMAClassifier:
        """Tabular Decision-Boundary Margin Alignment.

        T-DBMA keeps CDAN's conditional alignment, adds an additive angular
        margin only on labeled target-anchor rows, and gates target-side
        adversarial alignment by the predicted angular margin.  The target
        test partition is never passed to this class by the experiment runner.
        """

        def __init__(self, seed=42, n_classes=2, epochs=20, batch_size=256,
                     lr=1e-3, adaptation_weight=0.1, target_anchor_weight=1.0,
                     angular_margin=0.30, margin_gate=0.30, margin_scale=16.0,
                     max_adaptation_rows=20000, use_angular_margin=True,
                     use_target_anchor=True, use_boundary_gate=True):
            self.seed = seed
            self.n_classes = n_classes
            self.epochs = epochs
            self.batch_size = batch_size
            self.lr = lr
            self.adaptation_weight = adaptation_weight
            self.target_anchor_weight = target_anchor_weight
            self.angular_margin = angular_margin
            self.margin_gate = margin_gate
            self.margin_scale = margin_scale
            self.max_adaptation_rows = max_adaptation_rows
            self.use_angular_margin = use_angular_margin
            self.use_target_anchor = use_target_anchor
            self.use_boundary_gate = use_boundary_gate
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = None
            self.domain_discriminator = None
            self.history_ = []
            self.routing_diagnostics_ = {}

        def _sample_rows(self, X, y=None):
            X = np.asarray(X, dtype=np.float32)
            if len(X) <= self.max_adaptation_rows:
                return X, None if y is None else np.asarray(y, dtype=np.int64)
            rng = np.random.default_rng(self.seed)
            indices = rng.choice(len(X), self.max_adaptation_rows, replace=False)
            return X[indices], None if y is None else np.asarray(y, dtype=np.int64)[indices]

        @staticmethod
        def _conditional_features(features, probabilities):
            return torch.bmm(probabilities.unsqueeze(2), features.unsqueeze(1)).flatten(1)

        @staticmethod
        def _batch_indices(order, step, batch_size):
            positions = (torch.arange(batch_size, device=order.device) + step * batch_size) % len(order)
            return order[positions]

        def fit_adaptation(self, X_source, y_source, X_target_unlabeled,
                           X_target_calibration=None, y_target_calibration=None):
            set_seed(self.seed)
            Xs, ys = self._sample_rows(X_source, y_source)
            Xt, _ = self._sample_rows(X_target_unlabeled)
            n_features = Xs.shape[1]
            Xtc = (np.empty((0, n_features), dtype=np.float32)
                   if X_target_calibration is None else np.asarray(X_target_calibration, dtype=np.float32))
            ytc = (np.empty(0, dtype=np.int64)
                   if y_target_calibration is None else np.asarray(y_target_calibration, dtype=np.int64))
            self.model = _TDBMANet(n_features, self.n_classes).to(self.device)
            self.domain_discriminator = _DomainDiscriminator(64 * self.n_classes).to(self.device)
            parameters = list(self.model.parameters()) + list(self.domain_discriminator.parameters())
            optimizer = torch.optim.AdamW(parameters, lr=self.lr, weight_decay=1e-5)
            source_x = torch.tensor(Xs, dtype=torch.float32, device=self.device)
            source_y = torch.tensor(ys, dtype=torch.long, device=self.device)
            target_x = torch.tensor(Xt, dtype=torch.float32, device=self.device)
            calibration_x = torch.tensor(Xtc, dtype=torch.float32, device=self.device)
            calibration_y = torch.tensor(ytc, dtype=torch.long, device=self.device)
            source_steps = max(1, int(np.ceil(len(source_x) / self.batch_size)))
            target_steps = max(1, int(np.ceil(len(target_x) / self.batch_size)))
            calibration_steps = max(1, int(np.ceil(len(calibration_x) / self.batch_size))) if len(calibration_y) else 0
            steps = max(source_steps, target_steps, calibration_steps)
            classification_loss = nn.CrossEntropyLoss()
            domain_loss = nn.BCEWithLogitsLoss(reduction="none")
            self.model.train()
            self.domain_discriminator.train()
            history = []
            for epoch in range(self.epochs):
                source_order = torch.randperm(len(source_x), device=self.device)
                target_order = torch.randperm(len(target_x), device=self.device)
                progress = epoch / max(1, self.epochs - 1)
                grl_coefficient = 2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0
                gate_fractions = []
                losses = []
                for step in range(steps):
                    source_indices = self._batch_indices(source_order, step, self.batch_size)
                    target_indices = self._batch_indices(target_order, step, self.batch_size)
                    source_output = self.model(source_x[source_indices])
                    target_output = self.model(target_x[target_indices])
                    loss = classification_loss(source_output[1], source_y[source_indices])

                    if len(calibration_y) and self.use_target_anchor:
                        calibration_indices = (torch.arange(self.batch_size, device=self.device)
                                               + step * self.batch_size) % len(calibration_x)
                        calibration_features, _ = self.model(calibration_x[calibration_indices])
                        calibration_labels = calibration_y[calibration_indices]
                        if self.use_angular_margin:
                            calibration_logits = self.model.margin_logits(
                                calibration_features, calibration_labels,
                                scale=self.margin_scale, margin=self.angular_margin,
                            )
                        else:
                            calibration_logits = self.model(calibration_x[calibration_indices])[1]
                        loss = loss + self.target_anchor_weight * classification_loss(
                            calibration_logits, calibration_labels
                        )

                    source_probabilities = torch.softmax(source_output[1], dim=1)
                    target_probabilities = torch.softmax(target_output[1], dim=1)
                    target_cosine = self.model.cosine_logits(target_output[0])
                    target_prediction = target_cosine.argmax(dim=1)
                    true_cosine = target_cosine.gather(1, target_prediction.unsqueeze(1)).squeeze(1)
                    competing_cosine = target_cosine.masked_fill(
                        F.one_hot(target_prediction, num_classes=self.n_classes).bool(), -torch.inf
                    ).max(dim=1).values
                    target_gate = ((true_cosine - competing_cosine > self.margin_gate).float()
                                   if self.use_boundary_gate else torch.ones_like(true_cosine)).detach()
                    gate_fractions.append(float(target_gate.mean().detach().cpu()))

                    source_domain = self._conditional_features(source_output[0], source_probabilities)
                    target_domain = self._conditional_features(target_output[0], target_probabilities)
                    domain_features = _GradientReversal.apply(
                        torch.cat([source_domain, target_domain], dim=0), grl_coefficient
                    )
                    domain_labels = torch.cat([
                        torch.zeros(len(source_domain), device=self.device),
                        torch.ones(len(target_domain), device=self.device),
                    ])
                    domain_values = domain_loss(self.domain_discriminator(domain_features), domain_labels)
                    source_domain_loss = domain_values[:len(source_domain)].mean()
                    target_values = domain_values[len(source_domain):]
                    target_domain_loss = ((target_values * target_gate).sum() / target_gate.sum()
                                          if target_gate.sum() > 0 else target_values.new_zeros(()))
                    loss = loss + self.adaptation_weight * (source_domain_loss + target_domain_loss)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(parameters, 5.0)
                    optimizer.step()
                    losses.append(float(loss.detach().cpu()))
                history.append({
                    "epoch": epoch + 1,
                    "loss": float(np.mean(losses)),
                    "target_margin_gate_fraction": float(np.mean(gate_fractions)),
                })
            self.history_ = history
            self.classes_ = np.arange(self.n_classes, dtype=np.int64)
            self.routing_diagnostics_ = {
                "target_calibration_rows": int(len(ytc)),
                "angular_margin": self.angular_margin,
                "margin_gate": self.margin_gate,
                "margin_scale": self.margin_scale,
                "use_angular_margin": self.use_angular_margin,
                "use_target_anchor": self.use_target_anchor,
                "use_boundary_gate": self.use_boundary_gate,
                "device": self.device,
                "architecture": "T-DBMA",
            }
            self.model.eval()
            self.domain_discriminator.eval()
            return self

        def fit(self, X, y, X_target_unlabeled=None, X_target_calibration=None,
                y_target_calibration=None):
            Xt = X if X_target_unlabeled is None else X_target_unlabeled
            return self.fit_adaptation(X, y, Xt, X_target_calibration, y_target_calibration)

        def predict_proba(self, X):
            if self.model is None:
                raise RuntimeError("T-DBMA must be fitted before prediction")
            with torch.no_grad():
                tensor = torch.tensor(np.asarray(X), dtype=torch.float32, device=self.device)
                return torch.softmax(self.model(tensor)[1], dim=1).cpu().numpy()

        def predict(self, X):
            return self.predict_proba(X).argmax(axis=1)


    class _DriftCCRANet(nn.Module):
        """Dual-path network used by the full DRIFT-CCRA v2 adapter."""

        def __init__(self, n_features, n_classes, stable_indices, drifting_indices,
                     residual_strength=0.25, route_weights=None,
                     soft_routing=False):
            super().__init__()
            self.stable_indices = torch.tensor(stable_indices, dtype=torch.long)
            self.drifting_indices = torch.tensor(drifting_indices, dtype=torch.long)
            self.residual_strength = residual_strength
            self.soft_routing = bool(soft_routing)
            if self.soft_routing:
                if route_weights is None:
                    raise ValueError("soft routing requires route_weights")
                self.register_buffer(
                    "route_weights",
                    torch.tensor(route_weights, dtype=torch.float32),
                )
                stable_width = max(1, n_features)
                drifting_width = max(1, n_features)
            else:
                self.register_buffer(
                    "route_weights",
                    torch.empty(0, dtype=torch.float32),
                )
                stable_width = max(1, len(stable_indices))
                drifting_width = max(1, len(drifting_indices))
            self.stable_encoder = nn.Sequential(
                nn.Linear(stable_width, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.15)
            )
            self.drift_encoder = nn.Sequential(
                nn.Linear(drifting_width, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.15)
            )
            self.residual_network = nn.Sequential(
                nn.Linear(drifting_width, 64), nn.ReLU(), nn.Dropout(0.10),
                nn.Linear(64, drifting_width), nn.Tanh()
            )
            self.fusion = nn.Sequential(
                nn.Linear(128, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.15)
            )
            self.classifier = nn.Linear(64, n_classes)

        def forward(self, x):
            if self.soft_routing:
                drifting_weight = self.route_weights.to(x.device).unsqueeze(0)
                stable = x * (1.0 - drifting_weight)
                drifting = x * drifting_weight
                residual = self.residual_network(drifting) * self.residual_strength
            else:
                stable = x.index_select(1, self.stable_indices.to(x.device))
                if len(self.drifting_indices) == 0:
                    drifting = x.new_zeros((x.shape[0], 1))
                    residual = x.new_zeros((x.shape[0], 1))
                else:
                    drifting = x.index_select(1, self.drifting_indices.to(x.device))
                    residual = self.residual_network(drifting) * self.residual_strength
            corrected_drifting = drifting + residual
            stable_latent = self.stable_encoder(stable)
            drifting_latent = self.drift_encoder(corrected_drifting)
            fused = self.fusion(torch.cat([stable_latent, drifting_latent], dim=1))
            return {
                "stable": stable_latent,
                "drifting": drifting_latent,
                "residual": residual,
                "features": fused,
                "logits": self.classifier(fused),
            }


    class DriftCCRANeuralClassifier:
        """Full Drift-Routed, Class-Conditional Residual Adaptation.

        This is the neural architecture described in the manuscript rationale:
        a variance-ratio feature router, stable-path conditional adversarial
        alignment, drifting-path residual correction, entropy-gated target
        pseudo-labels, and an optional labeled target anchor. Passing an empty
        calibration set gives a genuine unsupervised adaptation run; non-empty
        calibration data activates the label-budget anchor.
        """

        def __init__(self, seed=42, n_classes=2, epochs=20, batch_size=256,
                     lr=1e-3, adaptation_weight=0.1, target_anchor_weight=1.0,
                     entropy_threshold=0.50, variance_ratio_threshold=0.35,
                     residual_strength=0.25, residual_regularization=0.01,
                     max_adaptation_rows=20000, use_router=True,
                     use_residual=True, use_conditional_alignment=True,
                     use_entropy_gate=True, use_target_anchor=True,
                     dynamic_anchor_routing=False, routing_temperature=0.20):
            self.seed = seed
            self.n_classes = n_classes
            self.epochs = epochs
            self.batch_size = batch_size
            self.lr = lr
            self.adaptation_weight = adaptation_weight
            self.target_anchor_weight = target_anchor_weight
            self.entropy_threshold = entropy_threshold
            self.variance_ratio_threshold = variance_ratio_threshold
            self.residual_strength = residual_strength
            self.residual_regularization = residual_regularization
            self.max_adaptation_rows = max_adaptation_rows
            self.use_router = use_router
            self.use_residual = use_residual
            self.use_conditional_alignment = use_conditional_alignment
            self.use_entropy_gate = use_entropy_gate
            self.use_target_anchor = use_target_anchor
            self.dynamic_anchor_routing = dynamic_anchor_routing
            self.routing_temperature = routing_temperature
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = None
            self.domain_discriminator = None
            self.routing_diagnostics_ = {}

        def _sample_rows(self, X, y=None):
            X = np.asarray(X, dtype=np.float32)
            if len(X) <= self.max_adaptation_rows:
                return X, None if y is None else np.asarray(y, dtype=np.int64)
            rng = np.random.default_rng(self.seed)
            indices = rng.choice(len(X), self.max_adaptation_rows, replace=False)
            sampled_y = None if y is None else np.asarray(y, dtype=np.int64)[indices]
            return X[indices], sampled_y

        def _route_features(self, X_source, X_target, y_source=None,
                            X_target_calibration=None, y_target_calibration=None):
            if not self.use_router:
                stable_indices = np.arange(X_source.shape[1], dtype=np.int64)
                drifting_indices = np.asarray([], dtype=np.int64)
                self.routing_diagnostics_ = {
                    "variance_ratio_threshold": self.variance_ratio_threshold,
                    "variance_ratio": [],
                    "stable_indices": stable_indices.tolist(),
                    "drifting_indices": [],
                    "stable_feature_count": int(len(stable_indices)),
                    "drifting_feature_count": 0,
                    "router_disabled": True,
                }
                return stable_indices, drifting_indices, np.ones(X_source.shape[1], dtype=np.float32)
            source_mean = np.nanmean(X_source, axis=0)
            target_mean = np.nanmean(X_target, axis=0)
            source_std = np.nanstd(X_source, axis=0)
            target_std = np.nanstd(X_target, axis=0)
            denominator = source_std + target_std + 1e-6
            ratio = np.abs(source_mean - target_mean) / denominator
            routing_mode = "static_marginal"
            if (self.dynamic_anchor_routing and y_source is not None
                    and X_target_calibration is not None
                    and y_target_calibration is not None
                    and len(y_target_calibration) > 0):
                y_source = np.asarray(y_source, dtype=np.int64)
                Xtc = np.asarray(X_target_calibration, dtype=np.float32)
                ytc = np.asarray(y_target_calibration, dtype=np.int64)
                conditional_ratios = []
                global_target_mean = np.nanmean(Xtc, axis=0)
                global_target_std = np.nanstd(Xtc, axis=0)
                for class_id in range(self.n_classes):
                    source_class = X_source[y_source == class_id]
                    target_class = Xtc[ytc == class_id]
                    if len(source_class) == 0:
                        source_class_mean = source_mean
                        source_class_std = source_std
                    else:
                        source_class_mean = np.nanmean(source_class, axis=0)
                        source_class_std = np.nanstd(source_class, axis=0)
                    if len(target_class) == 0:
                        target_class_mean = global_target_mean
                        target_class_std = global_target_std
                    else:
                        target_class_mean = np.nanmean(target_class, axis=0)
                        target_class_std = np.nanstd(target_class, axis=0)
                    class_denominator = source_class_std + target_class_std + 1e-6
                    conditional_ratios.append(
                        np.abs(source_class_mean - target_class_mean) / class_denominator
                    )
                ratio = np.nanmean(np.asarray(conditional_ratios), axis=0)
                routing_mode = "dynamic_class_conditional_anchor"
            stable = ratio <= self.variance_ratio_threshold
            # Keep both pathways active even when a dataset is unusually
            # homogeneous or every feature exceeds the initial threshold.
            if stable.all():
                stable[np.argmax(ratio)] = False
            if not stable.any():
                stable[np.argmin(ratio)] = True
            stable_indices = np.flatnonzero(stable).astype(np.int64)
            drifting_indices = np.flatnonzero(~stable).astype(np.int64)
            route_weights = 1.0 / (1.0 + np.exp(
                -(ratio - self.variance_ratio_threshold)
                / max(1e-6, self.routing_temperature)
            ))
            self.routing_diagnostics_ = {
                "variance_ratio_threshold": self.variance_ratio_threshold,
                "variance_ratio": ratio.tolist(),
                "stable_indices": stable_indices.tolist(),
                "drifting_indices": drifting_indices.tolist(),
                "stable_feature_count": int(len(stable_indices)),
                "drifting_feature_count": int(len(drifting_indices)),
                "routing_mode": routing_mode,
                "route_weights": route_weights.tolist(),
            }
            return stable_indices, drifting_indices, route_weights

        @staticmethod
        def _conditional_features(features, probabilities):
            return torch.bmm(probabilities.unsqueeze(2), features.unsqueeze(1)).flatten(1)

        @staticmethod
        def _entropy(probabilities):
            probabilities = probabilities.clamp_min(1e-8)
            entropy = -(probabilities * probabilities.log()).sum(dim=1)
            return entropy / np.log(probabilities.shape[1])

        @staticmethod
        def _batch_indices(order, step, batch_size):
            positions = (torch.arange(batch_size, device=order.device) + step * batch_size) % len(order)
            return order[positions]

        def fit_adaptation(self, X_source, y_source, X_target_unlabeled,
                           X_target_calibration=None, y_target_calibration=None):
            set_seed(self.seed)
            Xs, ys = self._sample_rows(X_source, y_source)
            Xt, _ = self._sample_rows(X_target_unlabeled)
            n_features = Xs.shape[1]
            Xtc = np.asarray(X_target_calibration, dtype=np.float32) if X_target_calibration is not None else np.empty((0, n_features), dtype=np.float32)
            ytc = np.asarray(y_target_calibration, dtype=np.int64) if y_target_calibration is not None else np.empty(0, dtype=np.int64)
            stable_indices, drifting_indices, route_weights = self._route_features(
                Xs, Xt, ys, Xtc, ytc
            )
            self.model = _DriftCCRANet(
                n_features, self.n_classes, stable_indices, drifting_indices,
                residual_strength=self.residual_strength if self.use_residual else 0.0,
                route_weights=route_weights,
                soft_routing=self.dynamic_anchor_routing,
            ).to(self.device)
            # The conditional discriminator receives the 64-dimensional
            # stable latent representation crossed with class probabilities.
            domain_width = 64 * self.n_classes if self.use_conditional_alignment else 64
            self.domain_discriminator = _DomainDiscriminator(domain_width).to(self.device)
            parameters = list(self.model.parameters()) + list(self.domain_discriminator.parameters())
            optimizer = torch.optim.AdamW(parameters, lr=self.lr, weight_decay=1e-5)
            source_x = torch.tensor(Xs, dtype=torch.float32, device=self.device)
            source_y = torch.tensor(ys, dtype=torch.long, device=self.device)
            target_x = torch.tensor(Xt, dtype=torch.float32, device=self.device)
            calibration_x = torch.tensor(Xtc, dtype=torch.float32, device=self.device)
            calibration_y = torch.tensor(ytc, dtype=torch.long, device=self.device)
            source_steps = max(1, int(np.ceil(len(source_x) / self.batch_size)))
            target_steps = max(1, int(np.ceil(len(target_x) / self.batch_size)))
            calibration_steps = max(1, int(np.ceil(len(calibration_x) / self.batch_size))) if len(calibration_y) > 0 else 0
            steps = max(source_steps, target_steps, calibration_steps)
            classification_loss = nn.CrossEntropyLoss()
            domain_loss = nn.BCEWithLogitsLoss(reduction="none")
            history = []
            self.model.train()
            self.domain_discriminator.train()
            for epoch in range(self.epochs):
                source_order = torch.randperm(len(source_x), device=self.device)
                target_order = torch.randperm(len(target_x), device=self.device)
                progress = epoch / max(1, self.epochs - 1)
                grl_coefficient = 2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0
                epoch_gate_fraction = []
                epoch_losses = []
                for step in range(steps):
                    source_indices = self._batch_indices(source_order, step, self.batch_size)
                    target_indices = self._batch_indices(target_order, step, self.batch_size)
                    xs_batch, ys_batch = source_x[source_indices], source_y[source_indices]
                    xt_batch = target_x[target_indices]
                    source_output = self.model(xs_batch)
                    target_output = self.model(xt_batch)
                    loss = classification_loss(source_output["logits"], ys_batch)
                    if len(calibration_y) > 0 and self.use_target_anchor:
                        calibration_indices = (torch.arange(self.batch_size, device=self.device)
                                               + step * self.batch_size) % len(calibration_x)
                        calibration_output = self.model(calibration_x[calibration_indices])
                        loss = loss + self.target_anchor_weight * classification_loss(
                            calibration_output["logits"], calibration_y[calibration_indices]
                        )
                    source_probabilities = torch.softmax(source_output["logits"], dim=1)
                    target_probabilities = torch.softmax(target_output["logits"], dim=1)
                    target_entropy = self._entropy(target_probabilities)
                    target_gate = ((target_entropy < self.entropy_threshold).float()
                                   if self.use_entropy_gate else torch.ones_like(target_entropy))
                    epoch_gate_fraction.append(float(target_gate.mean().detach().cpu()))
                    if self.use_conditional_alignment:
                        source_domain = self._conditional_features(source_output["stable"], source_probabilities)
                        target_domain = self._conditional_features(target_output["stable"], target_probabilities)
                    else:
                        source_domain = source_output["stable"]
                        target_domain = target_output["stable"]
                    domain_features = _GradientReversal.apply(
                        torch.cat([source_domain, target_domain], dim=0), grl_coefficient
                    )
                    domain_labels = torch.cat([
                        torch.zeros(len(source_domain), device=self.device),
                        torch.ones(len(target_domain), device=self.device),
                    ])
                    domain_values = domain_loss(self.domain_discriminator(domain_features), domain_labels)
                    source_domain_loss = domain_values[:len(source_domain)].mean()
                    target_domain_values = domain_values[len(source_domain):]
                    if float(target_gate.sum().detach().cpu()) > 0:
                        target_domain_loss = (target_domain_values * target_gate).sum() / target_gate.sum()
                    else:
                        # Avoid an all-zero adaptation signal during early
                        # epochs when predictions are still uncertain.
                        target_domain_loss = target_domain_values.mean()
                    loss = loss + self.adaptation_weight * (source_domain_loss + target_domain_loss)
                    residual_regularizer = (
                        source_output["residual"].pow(2).mean()
                        + target_output["residual"].pow(2).mean()
                    )
                    if not self.use_residual:
                        residual_regularizer = residual_regularizer * 0.0
                    if len(calibration_y) > 0 and self.use_target_anchor:
                        residual_regularizer = residual_regularizer + calibration_output["residual"].pow(2).mean()
                    loss = loss + self.residual_regularization * residual_regularizer
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(parameters, 5.0)
                    optimizer.step()
                    epoch_losses.append(float(loss.detach().cpu()))
                history.append({
                    "epoch": epoch + 1,
                    "loss": float(np.mean(epoch_losses)),
                    "target_confidence_gate_fraction": float(np.mean(epoch_gate_fraction)),
                })
            self.classes_ = np.arange(self.n_classes, dtype=np.int64)
            self.history_ = history
            self.routing_diagnostics_["entropy_threshold"] = self.entropy_threshold
            self.routing_diagnostics_["target_calibration_rows"] = int(len(ytc))
            self.routing_diagnostics_["device"] = self.device
            self.routing_diagnostics_["use_router"] = self.use_router
            self.routing_diagnostics_["use_residual"] = self.use_residual
            self.routing_diagnostics_["use_conditional_alignment"] = self.use_conditional_alignment
            self.routing_diagnostics_["use_entropy_gate"] = self.use_entropy_gate
            self.routing_diagnostics_["use_target_anchor"] = self.use_target_anchor
            self.routing_diagnostics_["dynamic_anchor_routing"] = self.dynamic_anchor_routing
            self.routing_diagnostics_["routing_temperature"] = self.routing_temperature
            self.model.eval()
            self.domain_discriminator.eval()
            return self

        def fit(self, X, y, X_target_unlabeled=None, X_target_calibration=None,
                y_target_calibration=None):
            Xt = X if X_target_unlabeled is None else X_target_unlabeled
            return self.fit_adaptation(X, y, Xt, X_target_calibration, y_target_calibration)

        def predict_proba(self, X):
            if self.model is None:
                raise RuntimeError("DRIFT-CCRA v2 must be fitted before prediction")
            with torch.no_grad():
                tensor = torch.tensor(np.asarray(X), dtype=torch.float32, device=self.device)
                return torch.softmax(self.model(tensor)["logits"], dim=1).cpu().numpy()

        def predict(self, X):
            return self.predict_proba(X).argmax(axis=1)
else:
    class MMDAdapterClassifier:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch is required for MMDAdapterClassifier")

    class DANNClassifier(MMDAdapterClassifier):
        pass

    class CDANClassifier(MMDAdapterClassifier):
        pass

    class DriftCCRANeuralClassifier(MMDAdapterClassifier):
        pass


if nn is not None:
    class CSGTANet(nn.Module):
        """Compact tabular CS-GTA: learned feature graph, graph convolution and attention."""
        def __init__(self, n_features: int, n_classes: int, hidden: int = 48):
            super().__init__()
            self.node_projection = nn.Linear(1, hidden)
            self.edge_mlp = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            self.graph_norm = nn.LayerNorm(hidden)
            self.attention = nn.MultiheadAttention(hidden, num_heads=4, batch_first=True)
            self.temporal = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
            self.classifier = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, n_classes))

        def forward(self, x):
            nodes = self.node_projection(x.unsqueeze(-1))
            left = nodes.unsqueeze(2).expand(-1, -1, nodes.size(1), -1)
            right = nodes.unsqueeze(1).expand(-1, nodes.size(1), -1, -1)
            logits = self.edge_mlp(torch.cat([left, right], dim=-1)).squeeze(-1)
            pair_logits = torch.stack([-logits, logits], dim=-1)
            adjacency = torch.nn.functional.gumbel_softmax(pair_logits, tau=1.0, hard=False, dim=-1)[..., 1]
            adjacency = adjacency * (1.0 - torch.eye(nodes.size(1), device=x.device).unsqueeze(0))
            adjacency = adjacency / (adjacency.sum(dim=-1, keepdim=True) + 1e-6)
            graph = self.graph_norm(torch.bmm(adjacency, nodes) + nodes)
            attended, _ = self.attention(graph, graph, graph, need_weights=False)
            temporal = self.temporal(attended.transpose(1, 2)).transpose(1, 2)
            return self.classifier((temporal + attended).mean(dim=1))


class CostSensitiveHingeLoss(nn.Module if nn is not None else object):
    def __init__(self, class_weights):
        if nn is not None:
            super().__init__()
        self.class_weights = class_weights

    def forward(self, logits, y):
        one_hot = torch.zeros_like(logits).scatter_(1, y.view(-1, 1), 1.0)
        signed = one_hot * 2.0 - 1.0
        margins = torch.relu(1.0 - signed * logits)
        return (margins * self.class_weights.to(logits.device)[y].unsqueeze(1)).mean()


class CostSensitiveGraphTransformer:
    def __init__(self, n_features=44, n_classes=2, seed=42, epochs=40, batch_size=128, lr=1e-3,
                 patience=6):
        self.n_features, self.n_classes, self.seed = n_features, n_classes, seed
        self.epochs, self.batch_size, self.lr, self.patience = epochs, batch_size, lr, patience
        self.device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
        self.model = None

    def fit(self, X, y, X_val=None, y_val=None, **_):
        if torch is None:
            raise RuntimeError("PyTorch is required for CS-GTA")
        set_seed(self.seed)
        self.model = CSGTANet(self.n_features, self.n_classes).to(self.device)
        counts = np.bincount(np.asarray(y, dtype=int), minlength=self.n_classes).astype(float)
        weights = torch.tensor(1.0 / np.maximum(counts, 1.0), dtype=torch.float32)
        weights = weights / weights.mean()
        loss_fn = CostSensitiveHingeLoss(weights)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)),
                            batch_size=self.batch_size, shuffle=True)
        X_val_t = None if X_val is None else torch.tensor(np.asarray(X_val), dtype=torch.float32, device=self.device)
        y_val_t = None if y_val is None else torch.tensor(np.asarray(y_val), dtype=torch.long, device=self.device)
        best_loss, best_state, bad_epochs = float("inf"), None, 0
        self.model.train()
        self.epochs_run = 0
        for epoch in range(self.epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad(set_to_none=True)
                loss_fn(self.model(xb), yb).backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
            self.model.eval()
            with torch.no_grad():
                monitor = loss_fn(self.model(X_val_t), y_val_t) if X_val_t is not None else loss_fn(self.model(torch.tensor(X, dtype=torch.float32, device=self.device)), torch.tensor(y, dtype=torch.long, device=self.device))
                monitor_value = float(monitor.detach().cpu())
            self.model.train()
            self.epochs_run = epoch + 1
            if monitor_value < best_loss - 1e-4:
                best_loss, bad_epochs = monitor_value, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        self.model.eval()
        with torch.no_grad():
            return torch.softmax(self.model(torch.tensor(X, dtype=torch.float32, device=self.device)), dim=1).cpu().numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


class DRNN(nn.Module if nn is not None else object):
    def __init__(self, n_features=44, hidden=64):
        if nn is not None:
            super().__init__()
            self.encoder = nn.GRU(n_features, hidden, batch_first=True)
            self.decoder = nn.GRU(hidden, hidden, batch_first=True)
            self.output = nn.Linear(hidden, n_features)

    def forward(self, x):
        _, h = self.encoder(x)
        decoded, _ = self.decoder(torch.zeros_like(x[:, :, :1]).repeat(1, 1, h.size(-1)), h)
        return self.output(decoded)


class DISFIDAEngine:
    """Benign-only DRNN autoencoder with statistical whisker thresholding."""
    def __init__(self, n_features=44, hidden=64, seed=42, epochs=15, lr=1e-3, l1=1e-6):
        self.n_features, self.hidden, self.seed = n_features, hidden, seed
        self.epochs, self.lr, self.l1 = epochs, lr, l1
        self.device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
        self.model, self.threshold = None, None

    def fit(self, X, y=None):
        if torch is None:
            raise RuntimeError("PyTorch is required for DISFIDA")
        set_seed(self.seed)
        X = np.asarray(X, dtype=np.float32)
        if y is not None:
            X = X[np.asarray(y) == 0]
        self.model = DRNN(self.n_features, self.hidden).to(self.device)
        tensor = torch.tensor(X[:, None, :], dtype=torch.float32)
        loader = DataLoader(TensorDataset(tensor), batch_size=256, shuffle=True)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.model.train()
        for _ in range(self.epochs):
            for (xb,) in loader:
                xb = xb.to(self.device)
                opt.zero_grad(set_to_none=True)
                recon = self.model(xb)
                loss = 0.5 * ((xb - recon) ** 2).mean() + self.l1 * sum(p.abs().sum() for p in self.model.parameters())
                loss.backward(); opt.step()
        scores = self.decision_function(X)
        q1, q3 = np.quantile(scores, [0.25, 0.75])
        self.threshold = float(q3 + 1.5 * (q3 - q1))
        return self

    def decision_function(self, X):
        self.model.eval()
        with torch.no_grad():
            xb = torch.tensor(np.asarray(X, dtype=np.float32)[:, None, :], device=self.device)
            return ((xb - self.model(xb)) ** 2).mean(dim=(1, 2)).cpu().numpy()

    def predict(self, X):
        return (self.decision_function(X) > self.threshold).astype(int)
