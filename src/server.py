from __future__ import annotations
"""FastAPI: /detect, /health, /alerts/history endpoints."""
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.data.preprocessor import Preprocessor
from src.detectors.cusum import CUSUMDetector
from src.detectors.isolation_forest import IsolationForestDetector
from src.detectors.lstm_ae import LSTMAEDetector
from src.ensemble import EnsembleDetector
from src.explainer import Explainer

MODEL_DIR = Path("models")
CONFIG_PATH = Path("config.yaml")

app = FastAPI(title="Network Anomaly Detector", version="1.0.0")

# Lazy-loaded globals
_prep: Preprocessor | None = None
_ensemble: EnsembleDetector | None = None
_explainer: Explainer | None = None
_alert_history: deque = deque(maxlen=1000)


def _load_models():
    global _prep, _ensemble, _explainer
    if _prep is not None:
        return
    if not (MODEL_DIR / "meta.json").exists():
        raise RuntimeError("Models not trained yet. Run scripts/train.py first.")
    from src.trainer import load_artifacts
    _prep, cusum, iso, lstm, _explainer, meta = load_artifacts(str(MODEL_DIR))
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    _ensemble = EnsembleDetector(
        detectors={"cusum": cusum, "isolation_forest": iso, "lstm_ae": lstm},
        weights=cfg["ensemble"]["weights"],
    )


class KPIPoint(BaseModel):
    timestamp: int
    rsrp_dbm: float
    rsrq_db: float
    throughput_mbps: float
    packet_loss_pct: float
    latency_ms: float
    handover_success_rate: float
    connected_ues: float
    bler_pct: float


class DetectRequest(BaseModel):
    cell_id: str
    window: list[KPIPoint]


class DetectResponse(BaseModel):
    cell_id: str
    is_anomaly: bool
    ensemble_score: float
    confidence: float
    detector_scores: dict[str, float]
    top_features: list[dict[str, Any]]
    latency_ms: float


@app.on_event("startup")
async def startup():
    try:
        _load_models()
    except RuntimeError:
        pass  # Server starts even without models; /detect will return 503


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": _prep is not None}


@app.post("/detect", response_model=DetectResponse)
def detect(req: DetectRequest):
    if _prep is None:
        try:
            _load_models()
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e))

    t0 = time.perf_counter()

    import pandas as pd
    from src.data.simulator import FEATURES

    rows = [{f: getattr(pt, f) for f in FEATURES} for pt in req.window]
    df = pd.DataFrame(rows)
    df["timestamp"] = [pt.timestamp for pt in req.window]
    df["cell_id"] = req.cell_id

    X = _prep.transform(df)

    inputs: dict[str, np.ndarray] = {
        "cusum": X,
        "isolation_forest": X,
    }
    # LSTM-AE needs windowed input
    try:
        windows = _prep.make_windows(X)
        inputs["lstm_ae"] = windows
    except ValueError:
        pass  # window too short; skip LSTM

    result = _ensemble.score(inputs)
    score = float(result.ensemble_score[-1])
    is_anom = bool(result.predictions[-1])
    conf = float(result.confidence[-1])
    det_scores = {k: float(v[-1]) for k, v in result.scores.items()}

    # SHAP attribution on last point
    top = _explainer.top_features(X[-1:], n=3)
    top_feat = [{"feature": f, "importance": round(v, 4)} for f, v in top]

    latency = (time.perf_counter() - t0) * 1000

    alert = {
        "cell_id": req.cell_id,
        "is_anomaly": is_anom,
        "ensemble_score": round(score, 4),
        "confidence": round(conf, 4),
        "timestamp": req.window[-1].timestamp,
    }
    _alert_history.append(alert)

    return DetectResponse(
        cell_id=req.cell_id,
        is_anomaly=is_anom,
        ensemble_score=round(score, 4),
        confidence=round(conf, 4),
        detector_scores=det_scores,
        top_features=top_feat,
        latency_ms=round(latency, 2),
    )


@app.get("/alerts/history")
def alert_history(limit: int = 100):
    items = list(_alert_history)[-limit:]
    return {"count": len(items), "alerts": items}
