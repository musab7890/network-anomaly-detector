from __future__ import annotations
"""PyTorch LSTM autoencoder: train, encode, reconstruct, score."""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

from src.detectors.base import BaseDetector


class _LSTMAutoencoder(nn.Module):
    def __init__(self, n_features: int, hidden_size: int, num_layers: int):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden_size, num_layers, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, hidden_size, num_layers, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        _, (h, c) = self.encoder(x)
        # Repeat last hidden state as decoder input
        seq_len = x.size(1)
        dec_in = h[-1].unsqueeze(1).repeat(1, seq_len, 1)
        dec_out, _ = self.decoder(dec_in, (h, c))
        return self.output_layer(dec_out)


class LSTMAEDetector(BaseDetector):
    name = "lstm_ae"

    def __init__(
        self,
        n_features: int = 8,
        hidden_size: int = 64,
        num_layers: int = 2,
        epochs: int = 30,
        batch_size: int = 64,
        lr: float = 0.001,
        threshold_percentile: float = 99.0,
        device: str | None = None,
    ):
        self.n_features = n_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.threshold_percentile = threshold_percentile
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._model: _LSTMAutoencoder | None = None
        self._threshold: float = 0.0

    def fit(self, X: np.ndarray) -> "LSTMAEDetector":
        # X: (n_windows, window_size, n_features)
        self._model = _LSTMAutoencoder(self.n_features, self.hidden_size, self.num_layers).to(self.device)
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        tensor = torch.FloatTensor(X).to(self.device)
        loader = DataLoader(TensorDataset(tensor), batch_size=self.batch_size, shuffle=True)

        self._model.train()
        for _ in range(self.epochs):
            for (batch,) in loader:
                optimizer.zero_grad()
                recon = self._model(batch)
                loss = criterion(recon, batch)
                loss.backward()
                optimizer.step()

        # Calibrate threshold on training reconstruction errors
        errors = self._reconstruction_errors(X)
        self._threshold = float(np.percentile(errors, self.threshold_percentile))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        errors = self._reconstruction_errors(X)
        # Normalise: clip at 3× threshold to avoid extreme values
        return np.clip(errors / (3 * self._threshold + 1e-8), 0.0, 1.0)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.score(X) >= threshold).astype(int)

    def _reconstruction_errors(self, X: np.ndarray) -> np.ndarray:
        self._model.eval()
        tensor = torch.FloatTensor(X).to(self.device)
        loader = DataLoader(TensorDataset(tensor), batch_size=256, shuffle=False)
        errors = []
        with torch.no_grad():
            for (batch,) in loader:
                recon = self._model(batch)
                mse = ((recon - batch) ** 2).mean(dim=(1, 2)).cpu().numpy()
                errors.append(mse)
        return np.concatenate(errors)

    def save(self, path: str | Path) -> None:
        torch.save({
            "state_dict": self._model.state_dict(),
            "threshold": self._threshold,
            "config": {
                "n_features": self.n_features,
                "hidden_size": self.hidden_size,
                "num_layers": self.num_layers,
            },
        }, path)

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "LSTMAEDetector":
        ckpt = torch.load(path, map_location="cpu")
        cfg = ckpt["config"]
        obj = cls(n_features=cfg["n_features"], hidden_size=cfg["hidden_size"], num_layers=cfg["num_layers"], device=device)
        obj._model = _LSTMAutoencoder(cfg["n_features"], cfg["hidden_size"], cfg["num_layers"])
        obj._model.load_state_dict(ckpt["state_dict"])
        obj._model.to(obj.device)
        obj._threshold = ckpt["threshold"]
        return obj
