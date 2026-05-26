import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ensemble import EnsembleDetector, DetectionResult
from src.detectors.cusum import CUSUMDetector
from src.detectors.isolation_forest import IsolationForestDetector


def _make_detectors(n=200):
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (n, 8)).astype(np.float32)
    cusum = CUSUMDetector().fit(X)
    iso = IsolationForestDetector(n_estimators=10).fit(X)
    return {"cusum": cusum, "isolation_forest": iso}, X


def test_score_returns_result():
    detectors, X = _make_detectors()
    ens = EnsembleDetector(detectors)
    result = ens.score({"cusum": X, "isolation_forest": X})
    assert isinstance(result, DetectionResult)


def test_ensemble_score_range():
    detectors, X = _make_detectors()
    ens = EnsembleDetector(detectors)
    result = ens.score({"cusum": X, "isolation_forest": X})
    assert result.ensemble_score.min() >= 0.0
    assert result.ensemble_score.max() <= 1.0


def test_predictions_binary():
    detectors, X = _make_detectors()
    ens = EnsembleDetector(detectors)
    result = ens.score({"cusum": X, "isolation_forest": X})
    assert set(np.unique(result.predictions)).issubset({0, 1})


def test_weights_normalised():
    detectors, _ = _make_detectors()
    ens = EnsembleDetector(detectors, weights={"cusum": 3, "isolation_forest": 7})
    assert abs(sum(ens.weights.values()) - 1.0) < 1e-6


def test_custom_weights_affect_score():
    detectors, X = _make_detectors()
    ens_eq = EnsembleDetector(detectors, weights={"cusum": 0.5, "isolation_forest": 0.5})
    ens_iso = EnsembleDetector(detectors, weights={"cusum": 0.0, "isolation_forest": 1.0})
    r_eq = ens_eq.score({"cusum": X, "isolation_forest": X})
    r_iso = ens_iso.score({"cusum": X, "isolation_forest": X})
    # iso-only ensemble score should equal iso detector scores
    iso_scores = detectors["isolation_forest"].score(X)
    np.testing.assert_allclose(r_iso.ensemble_score, iso_scores, atol=1e-5)
