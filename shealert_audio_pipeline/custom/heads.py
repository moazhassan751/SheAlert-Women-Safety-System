"""Classifier heads on frozen 2048-d YAMNet embeddings, with one uniform interface.

* ``FastRidgePath``: StandardScaler + RidgeClassifier for MANY alphas from ONE eigendecomposition
  of the weighted Gram matrix. Mathematically identical to sklearn's RidgeClassifier
  (targets in {-1, +1}, weighted centring for the intercept); tests/test_custom_pipeline.py checks
  the decision function against sklearn to 1e-6. Probabilities = softmax(decision), the exact form
  exported to TFLite (Dense softmax folding of the ridge).
* ``fit_logreg``: StandardScaler + multinomial LogisticRegression.
* ``fit_mlp``: the M0 architecture/recipe from head_experiments.py (2048-256-64-3, BN, dropout,
  Adam 1e-3, batch 64, <= 40 epochs, early stopping on the validation fold, patience 8).
All return objects with ``predict_proba(X)`` and ``n_params``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np

from experiment_protocol import softmax


def class_balanced_weights(y: np.ndarray) -> np.ndarray:
    """Weights so each class has equal total weight; mean weight = 1 (no silent rescaling)."""
    classes, counts = np.unique(y, return_counts=True)
    per = {c: len(y) / (len(classes) * n) for c, n in zip(classes, counts)}
    w = np.array([per[v] for v in y], dtype=np.float64)
    return w / w.mean()


@dataclass
class ScaledLinear:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray  # (d, 3)
    intercept: np.ndarray  # (3,)

    def decision(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.scale) @ self.coef + self.intercept

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return softmax(self.decision(x))

    @property
    def n_params(self) -> int:
        return int(self.coef.size + self.intercept.size)

    def folded_dense(self) -> tuple[np.ndarray, np.ndarray]:
        """Fold the scaler into one Dense layer: logits = x @ W + b (what the TFLite export ships)."""
        w = self.coef / self.scale[:, None]
        b = self.intercept - (self.mean / self.scale) @ self.coef
        return w, b


class FastRidgePath:
    """Fit StandardScaler + RidgeClassifier once, read out any alpha cheaply."""

    def __init__(self, x: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None, n_classes: int = 3):
        x = np.asarray(x, dtype=np.float64)
        self.mean = x.mean(axis=0)
        sd = x.std(axis=0)
        self.scale = np.where(sd > 0, sd, 1.0)
        xs = (x - self.mean) / self.scale
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        t = -np.ones((len(y), n_classes))
        t[np.arange(len(y)), y] = 1.0
        sw = w / w.sum()
        self.x_off = sw @ xs
        self.y_off = sw @ t
        xc, tc = xs - self.x_off, t - self.y_off
        gram = xc.T @ (xc * w[:, None])
        self.b = xc.T @ (tc * w[:, None])
        self.eigval, self.eigvec = np.linalg.eigh(gram)
        self.vtb = self.eigvec.T @ self.b

    def model(self, alpha: float) -> ScaledLinear:
        coef = self.eigvec @ (self.vtb / (self.eigval + alpha)[:, None])
        intercept = self.y_off - self.x_off @ coef
        return ScaledLinear(self.mean, self.scale, coef, intercept)


@dataclass
class SkModel:
    scaler: object
    clf: object

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(self.scaler.transform(x))

    @property
    def n_params(self) -> int:
        return int(self.clf.coef_.size + self.clf.intercept_.size)


def fit_logreg(x, y, C: float, sample_weight=None) -> SkModel:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(C=C, max_iter=3000)
    clf.fit(scaler.transform(x), y, sample_weight=sample_weight)
    return SkModel(scaler, clf)


@dataclass
class MlpModel:
    scaler: object
    keras_model: object
    best_epoch: int

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.keras_model.predict(self.scaler.transform(x), batch_size=512, verbose=0)

    @property
    def n_params(self) -> int:
        return int(self.keras_model.count_params())


def fit_mlp(x, y, seed: int, sample_weight=None, val: Optional[Sequence[np.ndarray]] = None, fixed_epochs: Optional[int] = None, max_epochs: int = 40) -> MlpModel:
    """M0 recipe. With ``val`` -> early stopping on it; with ``fixed_epochs`` -> refit without val."""
    import tensorflow as tf
    from sklearn.preprocessing import StandardScaler

    from head_experiments import build_m0_model

    tf.keras.utils.set_random_seed(int(seed))
    scaler = StandardScaler().fit(x)
    model = build_m0_model(feature_dim=x.shape[1], num_classes=3)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=tf.keras.losses.SparseCategoricalCrossentropy())
    fit_kwargs: Dict = dict(batch_size=64, verbose=0, sample_weight=sample_weight)
    if val is not None:
        cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
              tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6)]
        hist = model.fit(scaler.transform(x), y, validation_data=(scaler.transform(val[0]), val[1]), epochs=max_epochs, callbacks=cb, **fit_kwargs)
        best_epoch = int(np.argmin(hist.history["val_loss"]) + 1)
    else:
        model.fit(scaler.transform(x), y, epochs=int(fixed_epochs or 20), **fit_kwargs)
        best_epoch = int(fixed_epochs or 20)
    return MlpModel(scaler, model, best_epoch)
