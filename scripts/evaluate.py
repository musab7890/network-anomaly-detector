"""Precision, recall, F1, and latency-to-detect on labeled dataset."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import load_csv
from src.data.preprocessor import Preprocessor
from src.ensemble import EnsembleDetector
from src.trainer import load_artifacts
import yaml


def precision_recall_f1(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def latency_to_detect(y_true, y_pred, interval_seconds=60):
    """Mean time from anomaly start to first detection (minutes)."""
    latencies = []
    in_anom = False
    start = None
    detected = False
    for i, (yt, yp) in enumerate(zip(y_true, y_pred)):
        if yt == 1 and not in_anom:
            in_anom = True
            start = i
            detected = False
        if in_anom and yp == 1 and not detected:
            latencies.append((i - start) * interval_seconds / 60)
            detected = True
        if yt == 0 and in_anom:
            in_anom = False
    return float(np.mean(latencies)) if latencies else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic/kpis.csv")
    ap.add_argument("--models", default="models/")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    prep, cusum, iso, lstm, explainer, meta = load_artifacts(args.models)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    ensemble = EnsembleDetector(
        detectors={"cusum": cusum, "isolation_forest": iso, "lstm_ae": lstm},
        weights=cfg["ensemble"]["weights"],
    )

    df = load_csv(args.data)
    if "is_anomaly" not in df.columns:
        print("No 'is_anomaly' column — cannot evaluate without labels.")
        sys.exit(1)

    all_true, all_cusum, all_iso, all_lstm, all_ens = [], [], [], [], []

    for cell_id, cell_df in df.groupby("cell_id"):
        X = prep.transform(cell_df)
        y_true = cell_df["is_anomaly"].astype(int).values

        inputs = {"cusum": X, "isolation_forest": X}
        try:
            windows = prep.make_windows(X)
            inputs["lstm_ae"] = windows
        except ValueError:
            pass

        result = ensemble.score(inputs)
        n = len(result.ensemble_score)
        all_true.append(y_true[-n:])
        all_ens.append(result.predictions)
        all_cusum.append((result.scores.get("cusum", np.zeros(n)) >= 0.5).astype(int))
        all_iso.append((result.scores.get("isolation_forest", np.zeros(n)) >= 0.5).astype(int))
        if "lstm_ae" in result.scores:
            all_lstm.append((result.scores["lstm_ae"] >= 0.5).astype(int))
        else:
            all_lstm.append(np.zeros(n, dtype=int))

    yt = np.concatenate(all_true)
    detectors = {
        "LSTM Autoencoder": np.concatenate(all_lstm),
        "Isolation Forest": np.concatenate(all_iso),
        "CUSUM": np.concatenate(all_cusum),
        "Ensemble": np.concatenate(all_ens),
    }

    console = Console()
    table = Table(title="Evaluation Results")
    table.add_column("Detector", style="cyan")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("F1", justify="right")
    table.add_column("Latency-to-detect", justify="right")

    for name, yp in detectors.items():
        p, r, f1 = precision_recall_f1(yt, yp)
        lat = latency_to_detect(yt, yp)
        lat_str = f"{lat:.1f} min" if not np.isnan(lat) else "n/a"
        table.add_row(name, f"{p:.2f}", f"{r:.2f}", f"{f1:.2f}", lat_str)

    console.print(table)


if __name__ == "__main__":
    main()
