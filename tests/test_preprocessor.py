import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.preprocessor import Preprocessor
from src.data.simulator import FEATURES


def _make_df(n=120):
    rng = np.random.default_rng(0)
    data = {f: rng.normal(0, 1, n) for f in FEATURES}
    data["timestamp"] = pd.date_range("2024-01-01", periods=n, freq="1min")
    data["cell_id"] = "CELL-000"
    return pd.DataFrame(data)


def test_fit_transform_shape():
    df = _make_df(120)
    prep = Preprocessor(window_size=10)
    X = prep.fit_transform(df)
    assert X.shape == (120, len(FEATURES))


def test_transform_normalised():
    df = _make_df(200)
    prep = Preprocessor()
    X = prep.fit_transform(df)
    assert abs(X.mean()) < 0.1
    assert abs(X.std() - 1.0) < 0.1


def test_make_windows_shape():
    df = _make_df(120)
    prep = Preprocessor(window_size=10)
    X = prep.fit_transform(df)
    W = prep.make_windows(X)
    assert W.shape == (111, 10, len(FEATURES))


def test_make_windows_too_short():
    df = _make_df(5)
    prep = Preprocessor(window_size=10)
    X = prep.fit_transform(df)
    with pytest.raises(ValueError):
        prep.make_windows(X)


def test_forward_fill():
    df = _make_df(50)
    df.loc[5:8, FEATURES[0]] = np.nan
    prep = Preprocessor(window_size=5)
    X = prep.fit_transform(df)
    assert not np.isnan(X).any()
