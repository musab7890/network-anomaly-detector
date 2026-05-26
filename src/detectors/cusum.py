from __future__ import annotations
"""Page-Hinkley CUSUM detector — per-feature adaptive change detection."""
import numpy as np
from src.detectors.base import BaseDetector


class CUSUMDetector(BaseDetector):
    name = "cusum"

    def __init__(self, slack: float = 0.5, threshold: float = 5.0, warmup_steps: int = 60):
        self.slack = slack
        self.threshold = threshold
        self.warmup_steps = warmup_steps
        self._ref_mean: np.ndarray | None = None
        self._ref_std: np.ndarray | None = None
        self._score_threshold: float = 0.5

    def fit(self, X: np.ndarray) -> "CUSUMDetector":
        # X: (n_samples, n_features) — use first warmup_steps as reference
        ref = X[: self.warmup_steps]
        self._ref_mean = ref.mean(axis=0)
        self._ref_std = ref.std(axis=0) + 1e-8
        # Calibrate score threshold from training data
        scores = self.score(X)
        self._score_threshold = float(np.percentile(scores, 99))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Returns per-sample max CUSUM statistic across features, normalised to [0,1]."""
        n, f = X.shape
        S_pos = np.zeros(f)
        S_neg = np.zeros(f)
        scores = np.zeros(n)

        for t in range(n):
            z = (X[t] - self._ref_mean) / self._ref_std
            S_pos = np.maximum(0, S_pos + z - self.slack)
            S_neg = np.maximum(0, S_neg - z - self.slack)
            stat = np.max(np.maximum(S_pos, S_neg))
            scores[t] = stat

        # Normalise using sigmoid-like squash relative to threshold
        scores = 1 / (1 + np.exp(-(scores - self.threshold) / (self.threshold * 0.3)))
        return scores

    def predict(self, X: np.ndarray, threshold: float | None = None) -> np.ndarray:
        t = threshold if threshold is not None else self._score_threshold
        return (self.score(X) >= t).astype(int)

    def per_feature_cusum(self, X: np.ndarray) -> np.ndarray:
        """Returns (n_samples, n_features) raw CUSUM statistics for SHAP attribution."""
        n, f = X.shape
        S_pos = np.zeros(f)
        S_neg = np.zeros(f)
        out = np.zeros((n, f))
        for t in range(n):
            z = (X[t] - self._ref_mean) / self._ref_std
            S_pos = np.maximum(0, S_pos + z - self.slack)
            S_neg = np.maximum(0, S_neg - z - self.slack)
            out[t] = np.maximum(S_pos, S_neg)
        return out
