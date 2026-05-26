from __future__ import annotations
"""scikit-learn IsolationForest wrapper with calibrated [0,1] anomaly scores."""
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import IsolationForest

from src.detectors.base import BaseDetector


class IsolationForestDetector(BaseDetector):
    name = "isolation_forest"

    def __init__(self, n_estimators: int = 200, contamination: float = 0.01, random_state: int = 42):
        self._model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        self._score_min: float = 0.0
        self._score_max: float = 1.0

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        self._model.fit(X)
        raw = -self._model.score_samples(X)  # higher = more anomalous
        self._score_min = float(raw.min())
        self._score_max = float(raw.max()) + 1e-8
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        raw = -self._model.score_samples(X)
        return np.clip((raw - self._score_min) / (self._score_max - self._score_min), 0.0, 1.0)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.score(X) >= threshold).astype(int)

    def save(self, path: str | Path) -> None:
        joblib.dump({"model": self._model, "min": self._score_min, "max": self._score_max}, path)

    @classmethod
    def load(cls, path: str | Path) -> "IsolationForestDetector":
        d = joblib.load(path)
        obj = cls.__new__(cls)
        obj._model = d["model"]
        obj._score_min = d["min"]
        obj._score_max = d["max"]
        return obj
