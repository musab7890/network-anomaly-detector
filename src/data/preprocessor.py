from __future__ import annotations
"""Rolling z-score normalization, imputation, and sliding window assembly."""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field

from src.data.simulator import FEATURES


@dataclass
class Preprocessor:
    window_size: int = 60
    rolling_windows: list[int] = field(default_factory=lambda: [1, 5, 15])

    # Fitted parameters (per feature)
    _mean: np.ndarray | None = field(default=None, init=False, repr=False)
    _std: np.ndarray | None = field(default=None, init=False, repr=False)

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        vals = df[FEATURES].values.astype(np.float32)
        self._mean = np.nanmean(vals, axis=0)
        self._std = np.nanstd(vals, axis=0) + 1e-8
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Returns normalized+imputed array (n_samples, n_features)."""
        vals = df[FEATURES].values.astype(np.float32).copy()
        vals = _forward_fill(vals)
        vals = _linear_interpolate(vals)
        vals = (vals - self._mean) / self._std
        return vals

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    def make_windows(self, arr: np.ndarray) -> np.ndarray:
        """Slide a window over the time axis → (n_windows, window_size, n_features)."""
        n = len(arr)
        if n < self.window_size:
            raise ValueError(f"Array length {n} < window_size {self.window_size}")
        idx = np.arange(self.window_size)[None, :] + np.arange(n - self.window_size + 1)[:, None]
        return arr[idx]

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        return arr * self._std + self._mean


def _forward_fill(arr: np.ndarray) -> np.ndarray:
    for col in range(arr.shape[1]):
        mask = np.isnan(arr[:, col])
        if mask.any():
            idx = np.where(~mask, np.arange(len(mask)), 0)
            np.maximum.accumulate(idx, out=idx)
            arr[:, col] = arr[idx, col]
    return arr


def _linear_interpolate(arr: np.ndarray) -> np.ndarray:
    for col in range(arr.shape[1]):
        s = pd.Series(arr[:, col])
        arr[:, col] = s.interpolate(method="linear", limit_direction="both").values
    return arr
