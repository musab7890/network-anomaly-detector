from __future__ import annotations
"""CSV / DataFrame loader with schema validation."""
import pandas as pd
from pathlib import Path

from src.data.simulator import FEATURES

REQUIRED_COLS = {"timestamp", "cell_id"} | set(FEATURES)


def load_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    _validate(df)
    return df.sort_values(["cell_id", "timestamp"]).reset_index(drop=True)


def load_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    _validate(df)
    return df.sort_values(["cell_id", "timestamp"]).reset_index(drop=True)


def _validate(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df[list(FEATURES)].isnull().all(axis=1).any():
        raise ValueError("One or more rows have all-null feature values")
