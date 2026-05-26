from __future__ import annotations
"""Streamlit dashboard: live KPI chart, anomaly timeline, SHAP waterfall."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml
from pathlib import Path

st.set_page_config(page_title="Network Anomaly Detector", layout="wide")

CONFIG_PATH = Path("config.yaml")
MODEL_DIR = Path("models")


@st.cache_resource
def load_models():
    from src.trainer import load_artifacts
    return load_artifacts(str(MODEL_DIR))


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    from src.data.loader import load_csv
    return load_csv(path)


def run_detection(df: pd.DataFrame, cell_id: str):
    prep, cusum, iso, lstm, explainer, meta = load_models()
    from src.ensemble import EnsembleDetector
    import yaml
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)

    cell_df = df[df["cell_id"] == cell_id].copy()
    X = prep.transform(cell_df)

    inputs = {"cusum": X, "isolation_forest": X}
    try:
        windows = prep.make_windows(X)
        inputs["lstm_ae"] = windows
    except ValueError:
        pass

    ensemble = EnsembleDetector(
        detectors={"cusum": cusum, "isolation_forest": iso, "lstm_ae": lstm},
        weights=cfg["ensemble"]["weights"],
    )
    result = ensemble.score(inputs)
    return cell_df, X, result, explainer


st.title("Network Anomaly Detector")
st.caption("Ensemble LSTM-AE + Isolation Forest + CUSUM | SHAP attributions")

with st.sidebar:
    st.header("Data")
    data_path = st.text_input("CSV path", value="data/synthetic/kpis.csv")
    models_ready = (MODEL_DIR / "meta.json").exists()
    if not models_ready:
        st.warning("No trained models found. Run `python scripts/train.py` first.")

if not models_ready:
    st.info("Train models first: `python scripts/train.py --data data/synthetic/kpis.csv --out models/`")
    st.stop()

try:
    df = load_data(data_path)
except Exception as e:
    st.error(f"Could not load data: {e}")
    st.stop()

with st.sidebar:
    cell_ids = sorted(df["cell_id"].unique())
    cell_id = st.selectbox("Cell ID", cell_ids)
    feature = st.selectbox("KPI to display", [
        "rsrp_dbm", "rsrq_db", "throughput_mbps", "packet_loss_pct",
        "latency_ms", "handover_success_rate", "connected_ues", "bler_pct",
    ])

cell_df, X, result, explainer = run_detection(df, cell_id)
n = len(result.ensemble_score)
timestamps = cell_df["timestamp"].values[-n:]

# KPI + anomaly overlay
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=timestamps, y=cell_df[feature].values[-n:],
    name=feature, line=dict(color="#4C9BE8"),
))

anom_mask = result.predictions == 1
if anom_mask.any():
    fig.add_trace(go.Scatter(
        x=timestamps[anom_mask],
        y=cell_df[feature].values[-n:][anom_mask],
        mode="markers", name="Anomaly",
        marker=dict(color="red", size=6, symbol="x"),
    ))

fig.update_layout(title=f"{cell_id} — {feature}", height=320, margin=dict(t=40, b=20))
st.plotly_chart(fig, use_container_width=True)

# Ensemble score timeline
col1, col2 = st.columns(2)
with col1:
    score_fig = go.Figure()
    score_fig.add_trace(go.Scatter(
        x=timestamps, y=result.ensemble_score,
        fill="tozeroy", name="Ensemble score", line=dict(color="#E87B4C"),
    ))
    score_fig.add_hline(y=0.5, line_dash="dash", line_color="red", annotation_text="threshold")
    score_fig.update_layout(title="Ensemble Anomaly Score", height=260, margin=dict(t=40, b=20))
    st.plotly_chart(score_fig, use_container_width=True)

with col2:
    det_fig = go.Figure()
    colors = {"cusum": "#6B9E6B", "isolation_forest": "#9B6B9B", "lstm_ae": "#9B9B6B"}
    for det, scores in result.scores.items():
        det_fig.add_trace(go.Scatter(
            x=timestamps[-len(scores):], y=scores,
            name=det, line=dict(color=colors.get(det, "gray")),
        ))
    det_fig.update_layout(title="Per-Detector Scores", height=260, margin=dict(t=40, b=20))
    st.plotly_chart(det_fig, use_container_width=True)

# SHAP attribution for latest anomaly
anom_indices = np.where(anom_mask)[0]
if len(anom_indices) > 0:
    st.subheader("SHAP Attribution — Most Recent Anomaly")
    last_anom = anom_indices[-1]
    top = explainer.top_features(X[-n:][last_anom:last_anom+1], n=8)
    feats, vals = zip(*top)
    shap_fig = go.Figure(go.Bar(
        x=list(vals), y=list(feats), orientation="h",
        marker_color=["#E87B4C" if v > 0 else "#4C9BE8" for v in vals],
    ))
    shap_fig.update_layout(title="Feature Importance", height=300, margin=dict(t=40, b=20))
    st.plotly_chart(shap_fig, use_container_width=True)
else:
    st.info("No anomalies detected in current window for this cell.")

# Summary stats
st.subheader("Summary")
total = len(result.predictions)
n_anom = int(result.predictions.sum())
cols = st.columns(4)
cols[0].metric("Total points", total)
cols[1].metric("Anomalies", n_anom)
cols[2].metric("Anomaly rate", f"{n_anom/total*100:.2f}%")
cols[3].metric("Mean confidence", f"{result.confidence.mean():.2f}")
