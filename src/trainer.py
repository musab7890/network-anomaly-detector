from __future__ import annotations
"""Training pipeline: load data, fit all detectors, save artifacts."""
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

import yaml

from src.data.loader import load_csv
from src.data.preprocessor import Preprocessor
from src.detectors.cusum import CUSUMDetector
from src.detectors.isolation_forest import IsolationForestDetector
from src.detectors.lstm_ae import LSTMAEDetector
from src.explainer import Explainer


def train(data_path: str, out_dir: str, config_path: str = "config.yaml") -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {data_path}...")
    df = load_csv(data_path)

    # Use only normal rows for training
    if "is_anomaly" in df.columns:
        train_df = df[~df["is_anomaly"]].copy()
    else:
        train_df = df.copy()

    print(f"Training on {len(train_df):,} normal samples...")

    # Preprocessor
    prep = Preprocessor(
        window_size=cfg["preprocessing"]["window_size"],
        rolling_windows=cfg["preprocessing"]["rolling_windows"],
    )
    X = prep.fit_transform(train_df)
    joblib.dump(prep, out / "preprocessor.joblib")

    # CUSUM
    print("Fitting CUSUM...")
    ccfg = cfg["detectors"]["cusum"]
    cusum = CUSUMDetector(slack=ccfg["slack"], threshold=ccfg["threshold"], warmup_steps=ccfg["warmup_steps"])
    cusum.fit(X)
    joblib.dump(cusum, out / "cusum.joblib")

    # Isolation Forest
    print("Fitting Isolation Forest...")
    ifcfg = cfg["detectors"]["isolation_forest"]
    iso = IsolationForestDetector(
        n_estimators=ifcfg["n_estimators"],
        contamination=ifcfg["contamination"],
        random_state=ifcfg["random_state"],
    )
    iso.fit(X)
    iso.save(out / "isolation_forest.joblib")

    # LSTM AE
    print("Fitting LSTM Autoencoder (this may take a few minutes)...")
    lacfg = cfg["detectors"]["lstm_ae"]
    windows = prep.make_windows(X)
    lstm = LSTMAEDetector(
        n_features=X.shape[1],
        hidden_size=lacfg["hidden_size"],
        num_layers=lacfg["num_layers"],
        epochs=lacfg["epochs"],
        batch_size=lacfg["batch_size"],
        lr=lacfg["learning_rate"],
        threshold_percentile=lacfg["threshold_percentile"],
    )
    lstm.fit(windows)
    lstm.save(out / "lstm_ae.pt")

    # Explainer
    print("Fitting SHAP explainer...")
    explainer = Explainer(iso)
    explainer.fit(X)
    joblib.dump(explainer, out / "explainer.joblib")

    # Save metadata
    meta = {
        "n_train_samples": len(train_df),
        "n_features": int(X.shape[1]),
        "window_size": cfg["preprocessing"]["window_size"],
        "ensemble_weights": cfg["ensemble"]["weights"],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"All artifacts saved to {out}/")
    return meta


def load_artifacts(model_dir: str):
    d = Path(model_dir)
    prep = joblib.load(d / "preprocessor.joblib")
    cusum = joblib.load(d / "cusum.joblib")
    iso = IsolationForestDetector.load(d / "isolation_forest.joblib")
    meta = json.loads((d / "meta.json").read_text())
    lstm = LSTMAEDetector.load(d / "lstm_ae.pt")
    explainer = joblib.load(d / "explainer.joblib")
    return prep, cusum, iso, lstm, explainer, meta
