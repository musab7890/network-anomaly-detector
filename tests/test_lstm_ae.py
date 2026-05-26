import numpy as np
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detectors.lstm_ae import LSTMAEDetector


def _windows(n=100, win=10, feats=8, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, (n, win, feats)).astype(np.float32)


def test_fit_returns_self():
    W = _windows()
    det = LSTMAEDetector(n_features=8, hidden_size=16, num_layers=1, epochs=2, batch_size=32)
    assert det.fit(W) is det


def test_score_shape():
    W = _windows(80)
    det = LSTMAEDetector(n_features=8, hidden_size=16, num_layers=1, epochs=2, batch_size=32)
    det.fit(W)
    scores = det.score(W)
    assert scores.shape == (80,)


def test_score_range():
    W = _windows(80)
    det = LSTMAEDetector(n_features=8, hidden_size=16, num_layers=1, epochs=2, batch_size=32)
    det.fit(W)
    scores = det.score(W)
    assert scores.min() >= 0.0
    assert scores.max() <= 1.0


def test_anomaly_scores_higher():
    rng = np.random.default_rng(42)
    W_normal = rng.normal(0, 1, (100, 10, 8)).astype(np.float32)
    W_anom = rng.normal(10, 1, (20, 10, 8)).astype(np.float32)  # far from training dist
    det = LSTMAEDetector(n_features=8, hidden_size=16, num_layers=1, epochs=5, batch_size=32)
    det.fit(W_normal)
    assert det.score(W_anom).mean() > det.score(W_normal).mean()


def test_save_load(tmp_path):
    W = _windows(60)
    det = LSTMAEDetector(n_features=8, hidden_size=16, num_layers=1, epochs=2, batch_size=32)
    det.fit(W)
    path = tmp_path / "lstm.pt"
    det.save(path)
    loaded = LSTMAEDetector.load(path)
    np.testing.assert_allclose(det.score(W), loaded.score(W), atol=1e-5)
