from __future__ import annotations
"""Synthetic telecom KPI generator with realistic distributions and injected anomaly events."""
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional


FEATURES = [
    "rsrp_dbm",
    "rsrq_db",
    "throughput_mbps",
    "packet_loss_pct",
    "latency_ms",
    "handover_success_rate",
    "connected_ues",
    "bler_pct",
]

# Normal operating baselines per 3GPP TR 36.902 / industry benchmarks
_NORMAL = {
    "rsrp_dbm":             {"mean": -85.0,  "std": 8.0,   "low": -120.0, "high": -44.0},
    "rsrq_db":              {"mean": -10.0,  "std": 3.0,   "low": -20.0,  "high": -3.0},
    "throughput_mbps":      {"mean": 45.0,   "std": 15.0,  "low": 0.1,    "high": 150.0},
    "packet_loss_pct":      {"mean": 0.5,    "std": 0.4,   "low": 0.0,    "high": 5.0},
    "latency_ms":           {"mean": 25.0,   "std": 8.0,   "low": 5.0,    "high": 200.0},
    "handover_success_rate":{"mean": 97.5,   "std": 1.5,   "low": 70.0,   "high": 100.0},
    "connected_ues":        {"mean": 80.0,   "std": 25.0,  "low": 0.0,    "high": 300.0},
    "bler_pct":             {"mean": 5.0,    "std": 2.0,   "low": 0.0,    "high": 30.0},
}

# Anomaly types with per-feature impact deltas (in std units)
_ANOMALY_PATTERNS = {
    "coverage_degradation": {
        "rsrp_dbm": -3.5, "rsrq_db": -2.5, "handover_success_rate": -4.0,
    },
    "congestion": {
        "throughput_mbps": -2.5, "latency_ms": 4.0, "connected_ues": 3.5, "packet_loss_pct": 2.0,
    },
    "link_flap": {
        "packet_loss_pct": 6.0, "latency_ms": 5.0, "throughput_mbps": -3.0,
    },
    "interference": {
        "rsrq_db": -4.0, "bler_pct": 4.5, "throughput_mbps": -2.0,
    },
    "equipment_fault": {
        "throughput_mbps": -5.0, "connected_ues": -3.0, "bler_pct": 3.5, "packet_loss_pct": 3.0,
    },
}


@dataclass
class AnomalyEvent:
    cell_id: str
    start_idx: int
    end_idx: int
    anomaly_type: str


def generate(
    num_cells: int = 50,
    days: int = 30,
    interval_seconds: int = 60,
    anomaly_rate: float = 0.01,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[AnomalyEvent]]:
    rng = np.random.default_rng(seed)
    steps = int(days * 24 * 3600 / interval_seconds)
    timestamps = pd.date_range("2024-01-01", periods=steps, freq=f"{interval_seconds}s")

    records = []
    events: list[AnomalyEvent] = []

    for cell_idx in range(num_cells):
        cell_id = f"CELL-{cell_idx:03d}"
        data = _generate_normal_series(rng, steps)
        cell_events = _inject_anomalies(rng, data, cell_id, steps, anomaly_rate)
        events.extend(cell_events)

        df = pd.DataFrame(data, columns=FEATURES)
        df.insert(0, "timestamp", timestamps)
        df.insert(0, "cell_id", cell_id)
        df["is_anomaly"] = False
        for ev in cell_events:
            df.loc[ev.start_idx:ev.end_idx, "is_anomaly"] = True
            df.loc[ev.start_idx:ev.end_idx, "anomaly_type"] = ev.anomaly_type
        records.append(df)

    combined = pd.concat(records, ignore_index=True)
    if "anomaly_type" not in combined.columns:
        combined["anomaly_type"] = None
    combined["anomaly_type"] = combined["anomaly_type"].fillna("normal")
    return combined, events


def _generate_normal_series(rng: np.random.Generator, steps: int) -> np.ndarray:
    data = np.zeros((steps, len(FEATURES)))
    for i, feat in enumerate(FEATURES):
        p = _NORMAL[feat]
        # AR(1) process for temporal autocorrelation
        series = np.zeros(steps)
        series[0] = p["mean"]
        phi = 0.92  # autocorrelation coefficient
        noise_std = p["std"] * np.sqrt(1 - phi**2)
        for t in range(1, steps):
            series[t] = p["mean"] + phi * (series[t - 1] - p["mean"]) + rng.normal(0, noise_std)
        series = np.clip(series, p["low"], p["high"])
        # Diurnal pattern (load-driven KPIs)
        if feat in ("connected_ues", "throughput_mbps", "latency_ms"):
            hours = np.arange(steps) * (1 / 60)  # assuming 1-min intervals
            diurnal = np.sin(2 * np.pi * (hours - 8) / 24) * p["std"] * 0.5
            series = np.clip(series + diurnal, p["low"], p["high"])
        data[:, i] = series
    return data


def _inject_anomalies(
    rng: np.random.Generator,
    data: np.ndarray,
    cell_id: str,
    steps: int,
    rate: float,
) -> list[AnomalyEvent]:
    events = []
    pattern_names = list(_ANOMALY_PATTERNS.keys())
    t = 0
    while t < steps:
        gap = rng.geometric(rate)
        t += gap
        if t >= steps:
            break
        duration = int(rng.uniform(5, 30))  # 5–30 minute anomaly window
        end = min(t + duration, steps - 1)
        atype = rng.choice(pattern_names)
        pattern = _ANOMALY_PATTERNS[atype]
        for feat, delta_std in pattern.items():
            fidx = FEATURES.index(feat)
            p = _NORMAL[feat]
            data[t:end, fidx] += delta_std * p["std"]
            data[t:end, fidx] = np.clip(data[t:end, fidx], p["low"], p["high"])
        events.append(AnomalyEvent(cell_id, t, end, atype))
        t = end
    return events
