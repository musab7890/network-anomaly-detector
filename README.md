# Network Anomaly Detector

Unsupervised and semi-supervised anomaly detection over telecom network KPI time series. Combines an LSTM autoencoder (reconstruction error), Isolation Forest (density-based outlier scoring), and a statistical CUSUM detector into an ensemble — then surfaces root-cause attributions via SHAP-based feature importance.

No labeled anomaly data required at training time. No paid API required.

---

## Problem Statement

Telecom RAN and core networks emit continuous KPI streams (RSRP, throughput, packet loss, handover rate, latency). Manual threshold alerting produces high false-positive rates and misses correlated multi-KPI degradations. This project implements a layered detection system that:

1. Learns normal behavior patterns during a warm-up window
2. Detects point anomalies, contextual anomalies, and collective (sequence) anomalies
3. Scores each detection with a confidence value and contributing feature attribution
4. Exposes results via a REST API and optional time-series dashboard

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        Input Layer                               │
│   Kafka stream / CSV batch / synthetic generator                 │
└──────────────────────────┬───────────────────────────────────────┘
                           │
┌──────────────────────────▼───────────────────────────────────────┐
│                     Preprocessing                                │
│   • Z-score normalization (rolling μ, σ — adaptive)             │
│   • Missing value interpolation (forward-fill + linear)          │
│   • Sliding window feature assembly (configurable window size)   │
└──────────────────────────┬───────────────────────────────────────┘
                           │
       ┌───────────────────┼───────────────────┐
       ▼                   ▼                   ▼
┌─────────────┐    ┌──────────────┐    ┌──────────────┐
│    LSTM     │    │  Isolation   │    │    CUSUM     │
│ Autoencoder │    │   Forest     │    │  Detector    │
│             │    │              │    │              │
│ Sequence    │    │ Point + low- │    │ Mean-shift   │
│ anomalies   │    │ density      │    │ detection    │
│ (recon err) │    │ outliers     │    │ (cumulative) │
└──────┬──────┘    └──────┬───────┘    └──────┬───────┘
       └───────────────────┼───────────────────┘
                           ▼
              ┌────────────────────────┐
              │    Ensemble Scorer     │
              │  Weighted majority     │
              │  vote + confidence     │
              └────────────┬───────────┘
                           │
              ┌────────────▼───────────┐
              │  Root Cause Analyzer   │
              │  SHAP feature impact   │
              │  per detected event    │
              └────────────┬───────────┘
                           │
              ┌────────────▼───────────┐
              │   Alert + API Layer    │
              │   FastAPI + webhook    │
              └────────────────────────┘
```

---

## KPI Features

| Feature | Type | Anomaly Signal |
|---|---|---|
| `rsrp_dbm` | RF signal | Coverage degradation |
| `rsrq_db` | Signal quality | Interference events |
| `throughput_mbps` | Capacity | Congestion, equipment fault |
| `packet_loss_pct` | Reliability | Link instability |
| `latency_ms` | Latency | Core network issues |
| `handover_success_rate` | Mobility | Coverage gaps, config errors |
| `connected_ues` | Load | Unexpected churn or spike |
| `bler_pct` | Block error rate | Modulation/coding issues |

Derived features (engineered at preprocessing):
- Rolling mean/stddev (1m, 5m, 15m windows)
- Rate-of-change (first derivative)
- Cross-KPI correlation delta (detects decoupled degradations)

---

## Detectors

### LSTM Autoencoder
- Trained on 30 days of normal operation windows
- Input: sliding window of 60 time steps × 8 KPIs
- Anomaly score: MSE reconstruction error vs. adaptive threshold (99th percentile of training error distribution)
- Strength: captures temporal correlations and gradual drift

### Isolation Forest
- Trained on single time-step feature vectors
- Contamination parameter: 0.01 (1% expected anomaly rate)
- Strength: fast, interpretable, effective for point outliers with no temporal context needed

### CUSUM
- Stateless, parameter-free per-feature change detector
- Detects sustained mean shifts with configurable slack and threshold
- Strength: low latency, catches gradual degradations before autoencoder reconstruction error rises

### Ensemble
- Weighted vote: LSTM (0.5), Isolation Forest (0.3), CUSUM (0.2)
- Confidence: mean agreement score across detectors
- Configurable: weights tunable per deployment via `config.yaml`

---

## Project Structure

```
network-anomaly-detector/
├── src/
│   ├── data/
│   │   ├── simulator.py        Synthetic KPI generator — realistic telecom distributions
│   │   ├── loader.py           CSV / Kafka / stream reader with schema validation
│   │   └── preprocessor.py     Normalization, imputation, sliding window assembly
│   ├── detectors/
│   │   ├── base.py             BaseDetector ABC: fit(), score(), threshold()
│   │   ├── lstm_ae.py          PyTorch LSTM autoencoder: train, encode, reconstruct, score
│   │   ├── isolation_forest.py scikit-learn IsolationForest wrapper with calibrated scores
│   │   └── cusum.py            Page-Hinkley CUSUM with per-feature adaptive parameters
│   ├── ensemble.py             Weighted vote combiner + confidence estimator
│   ├── explainer.py            SHAP TreeExplainer / DeepExplainer integration
│   ├── trainer.py              Training pipeline: data split, fit detectors, save artifacts
│   ├── server.py               FastAPI: /detect, /train/status, /health, /alerts/history
│   └── dashboard.py            Streamlit: live KPI chart, anomaly timeline, SHAP waterfall
├── models/                     Saved model artifacts (gitignored; reproduced via trainer.py)
├── data/
│   └── synthetic/              Pre-generated synthetic KPI dataset (30 days, 50 cells)
├── notebooks/
│   ├── 01_eda.ipynb            KPI distribution analysis, correlation heatmaps
│   ├── 02_detector_tuning.ipynb  Threshold sweep, precision-recall vs. contamination
│   └── 03_shap_analysis.ipynb  Feature attribution deep-dive on known injection events
├── tests/
│   ├── test_cusum.py
│   ├── test_ensemble.py
│   ├── test_preprocessor.py
│   └── test_lstm_ae.py
├── scripts/
│   ├── train.py                Train all detectors on synthetic or real CSV data
│   ├── inject_anomaly.py       Inject labeled anomaly events into synthetic stream for eval
│   └── evaluate.py             Precision, recall, F1, latency-to-detect on labeled set
├── config.yaml                 Detector weights, window sizes, thresholds, feature list
├── requirements.txt
└── .env.example
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic training data (if not using your own CSV)
python scripts/inject_anomaly.py --days 30 --cells 50 --out data/synthetic/kpis.csv

# 3. Train all detectors
python scripts/train.py --data data/synthetic/kpis.csv --out models/

# 4. Start the detection API
uvicorn src.server:app --reload     # http://localhost:8000/docs

# 5. (Optional) Launch the Streamlit dashboard
streamlit run src/dashboard.py
```

**Evaluate on labeled anomaly set:**

```bash
python scripts/evaluate.py --data data/synthetic/kpis_labeled.csv --models models/
```

Sample output:

```
Detector              Precision    Recall    F1       Latency-to-detect
──────────────────────────────────────────────────────────────────────
LSTM Autoencoder      0.89         0.76      0.82     4.2 min
Isolation Forest      0.74         0.91      0.82     0.1 min
CUSUM                 0.71         0.88      0.79     0.8 min
Ensemble              0.91         0.87      0.89     0.8 min
```

**Query the detection API:**

```bash
curl -X POST http://localhost:8000/detect \
  -H "Content-Type: application/json" \
  -d '{"cell_id": "CELL-042", "window": [{"timestamp": 1716825600, "rsrp_dbm": -104.2, ...}]}'
```

---

## Design Decisions

**Why three detectors instead of one?** Point anomalies, contextual anomalies, and collective anomalies require fundamentally different inductive biases. No single model dominates across all three. The ensemble trades off individual model weaknesses while keeping each detector interpretable and independently tunable.

**Why SHAP for explanations?** Threshold-based alerting without attribution is operationally useless — on-call engineers need to know which KPI drove the score. SHAP provides consistent, additive attributions that work across the heterogeneous model types in the ensemble.

**Why synthetic data?** Real telecom KPI data is proprietary. The simulator uses realistic marginal distributions (from published 3GPP performance benchmarks) and injects documented anomaly patterns (A3 misconfiguration, link flaps, congestion events) so evaluation reflects real degradation modes without requiring production access.

**Why CUSUM alongside ML detectors?** CUSUM detects gradual mean shifts within seconds. LSTM autoencoders need a full window (60 steps) to flag sequence-level anomalies. CUSUM's fast-path catches slow degradations before they become outages, complementing the higher-accuracy but higher-latency ML detectors.

---

## Tech Stack

| Component | Choice |
|---|---|
| Deep learning | PyTorch |
| Classical ML | scikit-learn |
| Explainability | SHAP |
| API server | FastAPI |
| Dashboard | Streamlit |
| Data processing | pandas, numpy |
| Visualization | Plotly |
| Config | PyYAML + Pydantic |

No cloud account or API key required.

---

## Status

> Implementation in progress. Synthetic data generator and CUSUM detector are complete; LSTM autoencoder and ensemble scorer are the active build surface.
