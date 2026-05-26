from __future__ import annotations
"""BaseDetector ABC."""
from abc import ABC, abstractmethod
import numpy as np


class BaseDetector(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, X: np.ndarray) -> "BaseDetector":
        """X: (n_samples, n_features) or (n_samples, window, n_features)."""

    @abstractmethod
    def score(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores in [0, 1] for each sample."""

    @abstractmethod
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return binary labels: 1 = anomaly."""

    def threshold(self, X: np.ndarray, percentile: float = 99.0) -> float:
        scores = self.score(X)
        return float(np.percentile(scores, percentile))
