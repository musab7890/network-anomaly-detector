import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detectors.cusum import CUSUMDetector


def _normal(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, (n, 8)).astype(np.float32)


def test_fit_returns_self():
    det = CUSUMDetector()
    X = _normal()
    assert det.fit(X) is det


def test_score_shape():
    X = _normal(200)
    det = CUSUMDetector()
    det.fit(X)
    scores = det.score(X)
    assert scores.shape == (200,)


def test_score_range():
    X = _normal(200)
    det = CUSUMDetector()
    det.fit(X)
    scores = det.score(X)
    assert scores.min() >= 0.0
    assert scores.max() <= 1.0


def test_anomaly_scores_higher():
    rng = np.random.default_rng(1)
    X_normal = rng.normal(0, 1, (200, 8)).astype(np.float32)
    X_anom = rng.normal(5, 1, (20, 8)).astype(np.float32)  # large shift

    det = CUSUMDetector()
    det.fit(X_normal)
    normal_scores = det.score(X_normal).mean()
    anom_scores = det.score(X_anom).mean()
    assert anom_scores > normal_scores


def test_predict_binary():
    X = _normal(100)
    det = CUSUMDetector()
    det.fit(X)
    preds = det.predict(X)
    assert set(np.unique(preds)).issubset({0, 1})
