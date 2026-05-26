from __future__ import annotations
"""Weighted vote combiner + confidence estimator across the three detectors."""
from dataclasses import dataclass
import numpy as np

from src.detectors.base import BaseDetector


@dataclass
class DetectionResult:
    scores: dict[str, np.ndarray]   # detector_name → per-sample score
    ensemble_score: np.ndarray
    predictions: np.ndarray          # binary
    confidence: np.ndarray           # agreement across detectors


class EnsembleDetector:
    DEFAULT_WEIGHTS = {"lstm_ae": 0.5, "isolation_forest": 0.3, "cusum": 0.2}

    def __init__(
        self,
        detectors: dict[str, BaseDetector],
        weights: dict[str, float] | None = None,
        decision_threshold: float = 0.5,
        min_detectors: int = 2,
    ):
        self.detectors = detectors
        self.weights = weights or self.DEFAULT_WEIGHTS
        self.decision_threshold = decision_threshold
        self.min_detectors = min_detectors
        self._normalise_weights()

    def _normalise_weights(self) -> None:
        active = {k: v for k, v in self.weights.items() if k in self.detectors}
        total = sum(active.values())
        self.weights = {k: v / total for k, v in active.items()}

    def score(self, inputs: dict[str, np.ndarray]) -> DetectionResult:
        """
        inputs: mapping of detector_name → appropriate X for that detector.
        CUSUM + IsoForest expect (n, n_features); LSTM-AE expects (n_windows, win, n_features).
        Caller must align lengths — typically use point-level inputs for CUSUM/IF and
        pass the last window index scores aligned with point indices.
        """
        scores: dict[str, np.ndarray] = {}
        for name, detector in self.detectors.items():
            if name in inputs:
                scores[name] = detector.score(inputs[name])

        if not scores:
            raise ValueError("No detector produced scores")

        # Align to shortest length (window-based detectors produce fewer outputs)
        min_len = min(len(s) for s in scores.values())
        aligned = {k: v[-min_len:] for k, v in scores.items()}

        ensemble = np.zeros(min_len)
        for name, s in aligned.items():
            ensemble += self.weights.get(name, 0.0) * s

        # Confidence: fraction of detectors that agree with the ensemble decision
        binary = {k: (v >= self.decision_threshold).astype(float) for k, v in aligned.items()}
        stacked = np.stack(list(binary.values()), axis=1)
        ensemble_pred = (ensemble >= self.decision_threshold).astype(float)
        confidence = (stacked == ensemble_pred[:, None]).mean(axis=1)

        return DetectionResult(
            scores=aligned,
            ensemble_score=ensemble,
            predictions=ensemble_pred.astype(int),
            confidence=confidence,
        )
