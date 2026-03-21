"""
dee.models.lstm_model
=====================
LSTM base model for the Decorrelated Ensemble Engine.

Captures temporal autocorrelation and diurnal/synoptic patterns that
tree-based models miss.  Structurally independent of XGBoost — operates
on raw sequences rather than engineered features.

Architecture
------------
  Input     : 24-hour sequence of weather variables (shape: [B, 24, n_vars])
  Encoder   : 2-layer bidirectional LSTM, 128 hidden units, dropout=0.2
  Decoder   : Linear → residual power prediction (MW)

Training
--------
  Optimiser  : Adam, lr=1e-3, cosine annealing LR schedule
  Loss       : Huber (robust to large ramp events)
  Epochs     : 50, batch size 256
  Device     : auto-detects CUDA / MPS / CPU
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger("dee.models.lstm")

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    log.warning("torch not installed — LSTMResidualModel will raise on init")


# ---------------------------------------------------------------------------
# Sequence dataset builder
# ---------------------------------------------------------------------------

def build_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "target_residual",
    seq_len: int = 24,
    step: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a time-ordered DataFrame into overlapping (X, y) sequence pairs.

    Parameters
    ----------
    df          : Time-ordered feature DataFrame (single site, sorted by valid_time)
    feature_cols: Columns to use as input sequence features
    target_col  : Column to predict (target_residual)
    seq_len     : Lookback window in time steps (default 24 = 24 hours at 1h resolution)
    step        : Stride between windows

    Returns
    -------
    X : float32 array, shape (n_samples, seq_len, n_features)
    y : float32 array, shape (n_samples,)
    """
    X_list, y_list = [], []
    values = df[feature_cols].values.astype(np.float32)
    targets = df[target_col].values.astype(np.float32)

    for i in range(0, len(df) - seq_len, step):
        X_list.append(values[i : i + seq_len])
        y_list.append(targets[i + seq_len])

    if not X_list:
        raise ValueError(f"Not enough data to build sequences. "
                         f"Need > {seq_len} rows, got {len(df)}.")

    return np.stack(X_list), np.array(y_list)


# ---------------------------------------------------------------------------
# PyTorch model definition
# ---------------------------------------------------------------------------

if TORCH_AVAILABLE:
    class _LSTMNet(nn.Module):
        def __init__(
            self,
            n_features: int,
            hidden_size: int = 128,
            num_layers: int = 2,
            dropout: float = 0.2,
            bidirectional: bool = True,
        ) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=n_features,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
                bidirectional=bidirectional,
            )
            lstm_out_dim = hidden_size * (2 if bidirectional else 1)
            self.head = nn.Sequential(
                nn.LayerNorm(lstm_out_dim),
                nn.Linear(lstm_out_dim, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            # x: (batch, seq_len, n_features)
            lstm_out, _ = self.lstm(x)
            last = lstm_out[:, -1, :]       # take final time step
            return self.head(last).squeeze(-1)


# ---------------------------------------------------------------------------
# Trainer / inference wrapper
# ---------------------------------------------------------------------------

class LSTMResidualModel:
    """
    LSTM model that learns temporal patterns in NWP residuals.

    Parameters
    ----------
    seq_len         : Input sequence length in hours
    hidden_size     : LSTM hidden dimension
    num_layers      : Number of stacked LSTM layers
    dropout         : Dropout rate (applied between layers and in head)
    lr              : Initial Adam learning rate
    n_epochs        : Training epochs
    batch_size      : Mini-batch size
    model_dir       : Where to save / load artefacts
    """

    def __init__(
        self,
        seq_len: int = 24,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        lr: float = 1e-3,
        n_epochs: int = 50,
        batch_size: int = 256,
        model_dir: Path = Path("data/models/lstm"),
    ) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError("torch is required: pip install torch")

        self.seq_len = seq_len
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = lr
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.model_dir = model_dir

        self._net: Optional[_LSTMNet] = None
        self._feature_cols: list[str] = []
        self._device = _auto_device()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        df_train: pd.DataFrame,
        feature_cols: list[str],
        df_val: Optional[pd.DataFrame] = None,
    ) -> "LSTMResidualModel":
        """
        Train the LSTM on a time-ordered DataFrame.

        Parameters
        ----------
        df_train    : Training data (sorted by valid_time)
        feature_cols: Input feature columns
        df_val      : Optional validation data for loss tracking
        """
        self._feature_cols = feature_cols
        n_features = len(feature_cols)

        X_tr, y_tr = build_sequences(df_train, feature_cols, seq_len=self.seq_len)
        train_loader = _make_loader(X_tr, y_tr, self.batch_size, shuffle=True)

        val_loader = None
        if df_val is not None and len(df_val) > self.seq_len:
            X_val, y_val = build_sequences(df_val, feature_cols, seq_len=self.seq_len)
            val_loader = _make_loader(X_val, y_val, self.batch_size, shuffle=False)

        self._net = _LSTMNet(
            n_features=n_features,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self._device)

        optimiser = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=self.n_epochs, eta_min=1e-5
        )
        loss_fn = nn.HuberLoss(delta=1.0)

        log.info("Training LSTM on %d sequences, device=%s", len(X_tr), self._device)

        for epoch in range(1, self.n_epochs + 1):
            train_loss = _run_epoch(self._net, train_loader, loss_fn, optimiser, self._device)
            scheduler.step()

            if val_loader is not None and epoch % 10 == 0:
                val_loss = _eval_epoch(self._net, val_loader, loss_fn, self._device)
                log.info("Epoch %3d/%d  train_loss=%.4f  val_loss=%.4f  lr=%.6f",
                         epoch, self.n_epochs, train_loss, val_loss,
                         scheduler.get_last_lr()[0])
            elif epoch % 10 == 0:
                log.info("Epoch %3d/%d  train_loss=%.4f  lr=%.6f",
                         epoch, self.n_epochs, train_loss, scheduler.get_last_lr()[0])

        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Run inference on a time-ordered DataFrame.
        Returns residual predictions aligned to the last element of each window.
        """
        self._assert_fitted()
        X, _ = build_sequences(
            df.assign(target_residual=0.0),   # dummy target
            self._feature_cols,
            seq_len=self.seq_len,
        )
        self._net.eval()  # type: ignore[union-attr]
        with torch.no_grad():
            t = torch.tensor(X, dtype=torch.float32).to(self._device)
            preds = self._net(t).cpu().numpy()  # type: ignore[union-attr]
        return preds

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, run_tag: str = "latest") -> Path:
        self._assert_fitted()
        self.model_dir.mkdir(parents=True, exist_ok=True)
        path = self.model_dir / f"lstm_{run_tag}.pt"
        torch.save({
            "state_dict":   self._net.state_dict(),  # type: ignore[union-attr]
            "feature_cols": self._feature_cols,
            "hparams": {
                "seq_len": self.seq_len, "hidden_size": self.hidden_size,
                "num_layers": self.num_layers, "dropout": self.dropout,
            },
        }, path)
        log.info("LSTM model saved → %s", path)
        return path

    def load(self, n_features: int, run_tag: str = "latest") -> "LSTMResidualModel":
        path = self.model_dir / f"lstm_{run_tag}.pt"
        if not path.exists():
            raise FileNotFoundError(f"No saved LSTM at {path}")
        ckpt = torch.load(path, map_location=self._device)
        hp = ckpt["hparams"]
        self._net = _LSTMNet(
            n_features=n_features,
            hidden_size=hp["hidden_size"],
            num_layers=hp["num_layers"],
            dropout=hp["dropout"],
        ).to(self._device)
        self._net.load_state_dict(ckpt["state_dict"])
        self._feature_cols = ckpt["feature_cols"]
        log.info("LSTM model loaded ← %s", path)
        return self

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _assert_fitted(self) -> None:
        if self._net is None:
            raise RuntimeError("Model is not fitted. Call .fit() first.")


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _auto_device() -> "torch.device":
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _make_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> "DataLoader":
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=True)


def _run_epoch(
    net: "_LSTMNet",
    loader: "DataLoader",
    loss_fn: "nn.Module",
    optimiser: "torch.optim.Optimizer",
    device: "torch.device",
) -> float:
    net.train()
    total = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimiser.zero_grad()
        loss = loss_fn(net(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        optimiser.step()
        total += loss.item() * len(xb)
    return total / len(loader.dataset)  # type: ignore[arg-type]


def _eval_epoch(
    net: "_LSTMNet",
    loader: "DataLoader",
    loss_fn: "nn.Module",
    device: "torch.device",
) -> float:
    net.eval()
    total = 0.0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            total += loss_fn(net(xb), yb).item() * len(xb)
    return total / len(loader.dataset)  # type: ignore[arg-type]

