from __future__ import annotations
"""SHAP-based feature attribution for anomaly detections."""
import numpy as np
import shap
from dataclasses import dataclass

from src.data.simulator import FEATURES
from src.detectors.isolation_forest import IsolationForestDetector


@dataclass
class Attribution:
    feature_names: list[str]
    shap_values: np.ndarray      # (n_samples, n_features)
    base_value: float


class Explainer:
    def __init__(self, iso_detector: IsolationForestDetector):
        self._iso = iso_detector
        self._explainer: shap.TreeExplainer | None = None

    def fit(self, X_background: np.ndarray) -> "Explainer":
        # TreeExplainer works directly on the sklearn IsolationForest
        self._explainer = shap.TreeExplainer(self._iso._model, data=X_background[:200])
        return self

    def explain(self, X: np.ndarray) -> Attribution:
        if self._explainer is None:
            raise RuntimeError("Call fit() before explain()")
        sv = self._explainer.shap_values(X)
        # shap_values may be list for multi-output; IsoForest returns array
        if isinstance(sv, list):
            sv = sv[0]
        return Attribution(
            feature_names=FEATURES,
            shap_values=sv,
            base_value=float(self._explainer.expected_value)
            if not isinstance(self._explainer.expected_value, np.ndarray)
            else float(self._explainer.expected_value[0]),
        )

    def top_features(self, X: np.ndarray, n: int = 3) -> list[tuple[str, float]]:
        attr = self.explain(X)
        mean_abs = np.abs(attr.shap_values).mean(axis=0)
        idx = np.argsort(mean_abs)[::-1][:n]
        return [(FEATURES[i], float(mean_abs[i])) for i in idx]
