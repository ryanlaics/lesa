"""
Binary Attention Learned Index Model using Transformer for CDF prediction.
"""

import os
import json
import torch
import torch.nn as nn
import numpy as np
import math
from typing import List, Optional, Tuple
try:
    from tqdm import tqdm
except Exception:
    class _NoTqdm:
        def __init__(self, iterable, **kwargs):
            self.iterable = iterable
        def __iter__(self):
            return iter(self.iterable)
        def set_postfix(self, **kwargs):
            pass
    def tqdm(iterable, *args, **kwargs):
        return _NoTqdm(iterable, **kwargs)

class PositionalEncoding(nn.Module):
    """Injects some information about the relative or absolute position of the tokens in the sequence."""
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 32):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)

class BinaryAttentionLearnedIndexModel(nn.Module):
    """
    Learned Index Model using a Transformer Encoder to process binary representations of Hilbert Keys.
    """
    def __init__(self, num_bits: int = 32, d_model: int = 128, nhead: int = 4,
                num_encoder_layers: int = 3, dim_feedforward: int = 512,
                 dropout: float = 0.0, activation: str = 'relu'):
        super().__init__()
        self.num_bits = num_bits
        self.d_model = d_model
        self.max_hilbert_key = (2**num_bits) - 1

        # Embedding layer for binary bits (0 or 1)
        self.embedding = nn.Embedding(2, d_model)
        
        # Positional Encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=num_bits)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True
        )
        try:
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers, enable_nested_tensor=False)
        except Exception:
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # Output MLP head
        self.output_head = nn.Sequential(
            nn.Linear(d_model * num_bits, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the model.
        
        Args:
            x: Input tensor of binary representations, shape (batch_size, num_bits)
        
        Returns:
            Predicted CDF values (percentiles), shape (batch_size, 1)
        """
        # Convert binary input to integer type for embedding
        x = x.long()
        
        # Embedding and Positional Encoding
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x.permute(1, 0, 2)).permute(1, 0, 2) # Transformer expects (seq_len, batch, dim)

        # Transformer Encoder
        x = x.contiguous()
        x = self.transformer_encoder(x)

        # Flatten and pass through output head
        x = x.reshape(x.size(0), -1)
        x = self.output_head(x)
        
        return x

    def hilbert_key_to_binary(self, hilbert_keys: np.ndarray) -> np.ndarray:
        """
        Convert Hilbert keys to binary bit representation.
        """
        binary_repr = np.zeros((len(hilbert_keys), self.num_bits), dtype=np.float32)
        for i, key in enumerate(hilbert_keys):
            binary_str = format(int(key), f'0{self.num_bits}b')
            binary_repr[i] = [float(bit) for bit in binary_str]
        return binary_repr

    def predict_percentile(self, hilbert_key: int) -> float:
        """
        Predict the percentile for a single Hilbert key.
        """
        self.eval()
        with torch.no_grad():
            binary_input = self.hilbert_key_to_binary(np.array([hilbert_key]))
            x = torch.tensor(binary_input, dtype=torch.float32)
            prediction = self.forward(x).item()
        return prediction

    def predict_batch(self, hilbert_keys: np.ndarray) -> np.ndarray:
        """
        Predict percentiles for a batch of Hilbert keys.
        """
        self.eval()
        with torch.no_grad():
            binary_input = self.hilbert_key_to_binary(hilbert_keys)
            x = torch.tensor(binary_input, dtype=torch.float32)
            predictions = self.forward(x).numpy().flatten()
        return predictions


# ---------------------------------------------------------------------------
# Baselines (learned index variants) — simplified, calibration-friendly
# ---------------------------------------------------------------------------

def _normalized_ranks(values: np.ndarray) -> np.ndarray:
    """Compute rank-based CDF in (0,1] with average tie handling."""
    values = np.asarray(values)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    n = len(values)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        # average rank for ties, map to (0,1]
        avg_rank = 0.5 * (i + j - 1)
        cdf_value = (avg_rank + 1.0) / (n + 1.0)
        ranks[order[i:j]] = cdf_value
        i = j
    return ranks


def _read_global_bounds(data_dir: Optional[str], coords: Optional[np.ndarray] = None) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Read global bounds from data/global_stats.json if available; otherwise infer from coords.

    Only use global_stats.json if it contains valid min/max bounds; otherwise derive from coords.
    """
    if data_dir:
        stats_path = os.path.join(data_dir, "global_stats.json")
        if os.path.exists(stats_path):
            try:
                with open(stats_path, "r", encoding="utf-8") as f:
                    stats = json.load(f)
                has_bounds = all(k in stats for k in ("min_x", "max_x", "min_y", "max_y"))
                if has_bounds:
                    lon_min = float(stats["min_x"]) ; lon_max = float(stats["max_x"]) 
                    lat_min = float(stats["min_y"]) ; lat_max = float(stats["max_y"]) 
                    if lon_min < lon_max and lat_min < lat_max:
                        return (lon_min, lon_max), (lat_min, lat_max)
            except Exception:
                pass
    # Fallback: infer from coords with light padding
    if coords is None or coords.size == 0:
        # Neutral small range to avoid degenerate normalization; caller should replace ASAP.
        return (-1.0, 1.0), (-1.0, 1.0)
    min_x, max_x = float(coords[:, 0].min()), float(coords[:, 0].max())
    min_y, max_y = float(coords[:, 1].min()), float(coords[:, 1].max())
    span_x = max_x - min_x
    span_y = max_y - min_y
    pad_x = max(1.0, span_x * 0.01) if span_x > 0 else 1.0
    pad_y = max(1.0, span_y * 0.01) if span_y > 0 else 1.0
    return (min_x - pad_x, max_x + pad_x), (min_y - pad_y, max_y + pad_y)


def _hilbert_keys_from_coords(coords: np.ndarray, num_bits: int, lon_range: Tuple[float, float], lat_range: Tuple[float, float]) -> np.ndarray:
    """Compute Hilbert keys from coordinates using provided global bounds."""
    # Lazy import to avoid hard dependency at module import time
    from utils.hilbert_encoder import HilbertEncoder
    enc = HilbertEncoder(num_bits=num_bits, lon_range=lon_range, lat_range=lat_range, validate_inputs=False)
    return enc.encode_batch(coords)


class AffineCalibrator:
    """Post-hoc affine calibration: y ≈ alpha * y_pred + beta (clipped to [0,1])."""
    def __init__(self):
        self.alpha: float = 1.0
        self.beta: float = 0.0

    def fit(self, y_pred: np.ndarray, y_true: np.ndarray) -> "AffineCalibrator":
        y_pred = np.asarray(y_pred, dtype=np.float64)
        y_true = np.asarray(y_true, dtype=np.float64)
        X = np.vstack([y_pred, np.ones_like(y_pred)]).T
        try:
            params, *_ = np.linalg.lstsq(X, y_true, rcond=None)
            self.alpha = float(params[0])
            self.beta = float(params[1])
        except Exception:
            self.alpha, self.beta = 1.0, 0.0
        return self

    def transform(self, y_pred: np.ndarray) -> np.ndarray:
        y = self.alpha * np.asarray(y_pred, dtype=np.float64) + self.beta
        return np.clip(y, 0.0, 1.0)


class IsotonicCalibrator:
    """Post-hoc monotone calibration via PAV (isotonic regression)."""
    def __init__(self):
        self.x_sorted: Optional[np.ndarray] = None
        self.y_iso: Optional[np.ndarray] = None

    def fit(self, y_pred: np.ndarray, y_true: np.ndarray) -> "IsotonicCalibrator":
        y_pred = np.asarray(y_pred, dtype=np.float64)
        y_true = np.asarray(y_true, dtype=np.float64)
        order = np.argsort(y_pred)
        x = y_pred[order]
        y = y_true[order]
        y_iso = y.copy()
        blocks = [[i] for i in range(len(y_iso))]
        i = 0
        while i < len(blocks) - 1:
            avg_i = float(np.mean(y_iso[blocks[i]]))
            avg_j = float(np.mean(y_iso[blocks[i + 1]]))
            if avg_i > avg_j:
                blocks[i] = blocks[i] + blocks[i + 1]
                del blocks[i + 1]
                mean_val = float(np.mean(y_iso[blocks[i]]))
                for idx in blocks[i]:
                    y_iso[idx] = mean_val
                i = max(i - 1, 0)
            else:
                i += 1
        self.x_sorted = x
        self.y_iso = y_iso
        return self

    def transform(self, y_pred: np.ndarray) -> np.ndarray:
        assert self.x_sorted is not None and self.y_iso is not None
        yp = np.asarray(y_pred, dtype=np.float64)
        out = np.interp(yp, self.x_sorted, self.y_iso, left=0.0, right=1.0)
        return np.clip(out, 0.0, 1.0)


class HilbertMLPRegressor(nn.Module):
    """
    Baseline: small MLP on normalized Hilbert keys (scalar → CDF), with optional global bounds and post-hoc calibration.
    - No Sigmoid at the end; outputs are clamped to [0,1] to avoid saturation bias.
    """
    def __init__(self, num_bits: int = 32, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.num_bits = int(num_bits)
        self.max_key = float((1 << self.num_bits) - 1)
        self.model = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),  # no Sigmoid
        )
        self.calibrator = AffineCalibrator()
        self.lon_range: Optional[Tuple[float, float]] = None
        self.lat_range: Optional[Tuple[float, float]] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def fit_on_coords(self, coords: np.ndarray, data_dir: Optional[str] = None, epochs: int = 50, batch_size: int = 8192, lr: float = 1e-3, device: Optional[str] = None, val_split: float = 0.1, patience: int = 10) -> "HilbertMLPRegressor":
        device = torch.device(device) if device else (torch.device("mps") if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")))
        coords = np.asarray(coords, dtype=np.float64)
        self.lon_range, self.lat_range = _read_global_bounds(data_dir, coords)
        keys = _hilbert_keys_from_coords(coords, self.num_bits, self.lon_range, self.lat_range)
        targets = _normalized_ranks(keys).astype(np.float32)
        norm_keys = (keys.astype(np.float64) / self.max_key).astype(np.float32)

        # split
        n = norm_keys.shape[0]
        idx = np.arange(n)
        np.random.default_rng(42).shuffle(idx)
        n_val = int(n * val_split)
        val_idx, train_idx = idx[:n_val], idx[n_val:]
        X_train = torch.from_numpy(norm_keys[train_idx].reshape(-1, 1))
        y_train = torch.from_numpy(targets[train_idx].reshape(-1, 1))
        X_val = torch.from_numpy(norm_keys[val_idx].reshape(-1, 1))
        y_val = torch.from_numpy(targets[val_idx].reshape(-1, 1))

        train_ds = torch.utils.data.TensorDataset(X_train, y_train)
        train_dl = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        self.to(device)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.MSELoss()
        best_val = float("inf")
        best_state = None
        no_improve = 0
        for ep in range(epochs):
            self.train()
            pbar = tqdm(train_dl, desc=f"HilbertMLPRegressor epoch {ep+1}/{epochs}", dynamic_ncols=True, leave=False)
            for xb, yb in pbar:
                xb = xb.to(device); yb = yb.to(device)
                opt.zero_grad()
                pred = self.forward(xb)
                loss = loss_fn(pred, yb)
                loss.backward(); opt.step()
                pbar.set_postfix(loss=float(loss.item()))
            # val
            self.eval()
            with torch.no_grad():
                val_pred = self.forward(X_val.to(device)).cpu().numpy().ravel()
                val_true = y_val.numpy().ravel()
                val_pred = np.clip(val_pred, 0.0, 1.0)
                val_mse = float(np.mean((val_pred - val_true) ** 2))
            if val_mse < best_val - 1e-7:
                best_val = val_mse; best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}; no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break
        if best_state is not None:
            self.load_state_dict(best_state)
        # fit calibrator on val
        with torch.no_grad():
            val_pred = self.forward(X_val.to(device)).cpu().numpy().ravel()
        self.calibrator.fit(np.clip(val_pred, 0.0, 1.0), y_val.numpy().ravel())
        return self

    def predict_on_coords(self, coords: np.ndarray, batch_size: int = 16384, device: Optional[str] = None) -> np.ndarray:
        assert self.lon_range is not None and self.lat_range is not None
        device = torch.device(device) if device else torch.device("cpu")
        keys = _hilbert_keys_from_coords(coords.astype(np.float64), self.num_bits, self.lon_range, self.lat_range)
        norm_keys = (keys.astype(np.float64) / self.max_key).astype(np.float32)
        out = np.zeros(norm_keys.shape[0], dtype=np.float64)
        self.eval(); self.to(device)
        for s in range(0, norm_keys.shape[0], batch_size):
            e = min(s + batch_size, norm_keys.shape[0])
            xb = torch.from_numpy(norm_keys[s:e].reshape(-1, 1)).to(device)
            with torch.no_grad():
                pred = self.forward(xb).cpu().numpy().ravel()
            out[s:e] = pred
        out = np.clip(out, 0.0, 1.0)
        return self.calibrator.transform(out)


class BinaryMLPRegressor(nn.Module):
    """
    Baseline: embed binary Hilbert bits with a small MLP head.
    - Removes Sigmoid; uses post-hoc affine calibration to improve MAE/RMSE while preserving rank.
    """
    def __init__(self, num_bits: int = 32, d_model: int = 64, dropout: float = 0.1):
        super().__init__()
        self.num_bits = int(num_bits)
        self.d_model = int(d_model)
        self.embedding = nn.Embedding(2, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=num_bits)
        self.output_head = nn.Sequential(
            nn.Linear(d_model * num_bits, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1),
        )
        self.calibrator = AffineCalibrator()
        self.lon_range: Optional[Tuple[float, float]] = None
        self.lat_range: Optional[Tuple[float, float]] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.long()
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x.permute(1, 0, 2)).permute(1, 0, 2)
        x = x.reshape(x.size(0), -1)
        return self.output_head(x)

    @staticmethod
    def _bits_from_keys(keys: np.ndarray, num_bits: int) -> np.ndarray:
        bit_positions = np.arange(num_bits - 1, -1, -1, dtype=np.uint64)
        return ((keys[:, None].astype(np.uint64) >> bit_positions) & 1).astype(np.float32)

    def fit_on_coords(self, coords: np.ndarray, data_dir: Optional[str] = None, epochs: int = 50, batch_size: int = 8192, lr: float = 1e-3, device: Optional[str] = None, val_split: float = 0.1, patience: int = 10) -> "BinaryMLPRegressor":
        device = torch.device(device) if device else (torch.device("mps") if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")))
        coords = np.asarray(coords, dtype=np.float64)
        self.lon_range, self.lat_range = _read_global_bounds(data_dir, coords)
        keys = _hilbert_keys_from_coords(coords, self.num_bits, self.lon_range, self.lat_range)
        targets = _normalized_ranks(keys).astype(np.float32)
        bits = self._bits_from_keys(keys, self.num_bits)
        # split
        n = bits.shape[0]; idx = np.arange(n); np.random.default_rng(42).shuffle(idx)
        n_val = int(n * val_split)
        val_idx, train_idx = idx[:n_val], idx[n_val:]
        X_train = torch.from_numpy(bits[train_idx])
        y_train = torch.from_numpy(targets[train_idx].reshape(-1, 1))
        X_val = torch.from_numpy(bits[val_idx])
        y_val = torch.from_numpy(targets[val_idx].reshape(-1, 1))
        train_dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
        self.to(device)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.MSELoss(); best_val = float("inf"); best_state = None; no_improve = 0
        for ep in range(epochs):
            self.train()
            pbar = tqdm(train_dl, desc=f"BinaryMLPRegressor epoch {ep+1}/{epochs}", dynamic_ncols=True, leave=False)
            for xb, yb in pbar:
                xb = xb.to(device); yb = yb.to(device)
                opt.zero_grad(); pred = self.forward(xb); loss = loss_fn(pred, yb); loss.backward(); opt.step()
                pbar.set_postfix(loss=float(loss.item()))
            self.eval();
            with torch.no_grad():
                val_pred = self.forward(X_val.to(device)).cpu().numpy().ravel()
                val_true = y_val.numpy().ravel(); val_pred = np.clip(val_pred, 0.0, 1.0)
                val_mse = float(np.mean((val_pred - val_true) ** 2))
            if val_mse < best_val - 1e-7:
                best_val = val_mse; best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}; no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break
        if best_state is not None:
            self.load_state_dict(best_state)
        with torch.no_grad():
            val_pred = self.forward(X_val.to(device)).cpu().numpy().ravel()
        self.calibrator.fit(np.clip(val_pred, 0.0, 1.0), y_val.numpy().ravel())
        return self

    def predict_on_coords(self, coords: np.ndarray, batch_size: int = 16384, device: Optional[str] = None) -> np.ndarray:
        assert self.lon_range is not None and self.lat_range is not None
        device = torch.device(device) if device else torch.device("cpu")
        keys = _hilbert_keys_from_coords(coords.astype(np.float64), self.num_bits, self.lon_range, self.lat_range)
        bits = self._bits_from_keys(keys, self.num_bits)
        out = np.zeros(bits.shape[0], dtype=np.float64)
        self.eval(); self.to(device)
        for s in range(0, bits.shape[0], batch_size):
            e = min(s + batch_size, bits.shape[0])
            xb = torch.from_numpy(bits[s:e]).to(device)
            with torch.no_grad():
                pred = self.forward(xb).cpu().numpy().ravel()
            out[s:e] = pred
        out = np.clip(out, 0.0, 1.0)
        return self.calibrator.transform(out)


class BitConvRegressor(nn.Module):
    """
    Baseline: simple 1D conv over binary bit sequence → pooled → MLP head.
    - No Sigmoid at the end; adds post-hoc calibration.
    """
    def __init__(self, num_bits: int = 32, d_model: int = 32, conv_channels: int = 64, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        assert kernel_size > 0 and kernel_size % 2 == 1
        self.num_bits = int(num_bits)
        self.d_model = int(d_model)
        self.embedding = nn.Embedding(2, d_model)
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, conv_channels, kernel_size, padding=kernel_size // 2), nn.ReLU(),
            nn.Conv1d(conv_channels, conv_channels, kernel_size, padding=kernel_size // 2), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(conv_channels, 64), nn.ReLU(), nn.Linear(64, 1))
        self.calibrator = AffineCalibrator()
        self.lon_range: Optional[Tuple[float, float]] = None
        self.lat_range: Optional[Tuple[float, float]] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.long()
        x = self.embedding(x)
        x = x.permute(0, 2, 1)  # (batch, d_model, seq)
        x = self.conv(x)
        x = self.pool(x).squeeze(-1)
        return self.head(x)

    @staticmethod
    def _bits_from_keys(keys: np.ndarray, num_bits: int) -> np.ndarray:
        bit_positions = np.arange(num_bits - 1, -1, -1, dtype=np.uint64)
        return ((keys[:, None].astype(np.uint64) >> bit_positions) & 1).astype(np.float32)

    def fit_on_coords(self, coords: np.ndarray, data_dir: Optional[str] = None, epochs: int = 50, batch_size: int = 8192, lr: float = 1e-3, device: Optional[str] = None, val_split: float = 0.1, patience: int = 10) -> "BitConvRegressor":
        device = torch.device(device) if device else (torch.device("mps") if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")))
        coords = np.asarray(coords, dtype=np.float64)
        self.lon_range, self.lat_range = _read_global_bounds(data_dir, coords)
        keys = _hilbert_keys_from_coords(coords, self.num_bits, self.lon_range, self.lat_range)
        targets = _normalized_ranks(keys).astype(np.float32)
        bits = self._bits_from_keys(keys, self.num_bits)
        # split
        n = bits.shape[0]; idx = np.arange(n); np.random.default_rng(42).shuffle(idx)
        n_val = int(n * val_split)
        val_idx, train_idx = idx[:n_val], idx[n_val:]
        X_train = torch.from_numpy(bits[train_idx])
        y_train = torch.from_numpy(targets[train_idx].reshape(-1, 1))
        X_val = torch.from_numpy(bits[val_idx])
        y_val = torch.from_numpy(targets[val_idx].reshape(-1, 1))
        train_dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
        self.to(device)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.MSELoss(); best_val = float("inf"); best_state = None; no_improve = 0
        for ep in range(epochs):
            self.train()
            pbar = tqdm(train_dl, desc=f"BitConvRegressor epoch {ep+1}/{epochs}", dynamic_ncols=True, leave=False)
            for xb, yb in pbar:
                xb = xb.to(device); yb = yb.to(device)
                opt.zero_grad(); pred = self.forward(xb); loss = loss_fn(pred, yb); loss.backward(); opt.step()
                pbar.set_postfix(loss=float(loss.item()))
            self.eval();
            with torch.no_grad():
                val_pred = self.forward(X_val.to(device)).cpu().numpy().ravel()
                val_true = y_val.numpy().ravel(); val_pred = np.clip(val_pred, 0.0, 1.0)
                val_mse = float(np.mean((val_pred - val_true) ** 2))
            if val_mse < best_val - 1e-7:
                best_val = val_mse; best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}; no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break
        if best_state is not None:
            self.load_state_dict(best_state)
        with torch.no_grad():
            val_pred = self.forward(X_val.to(device)).cpu().numpy().ravel()
        self.calibrator.fit(np.clip(val_pred, 0.0, 1.0), y_val.numpy().ravel())
        return self

    def predict_on_coords(self, coords: np.ndarray, batch_size: int = 16384, device: Optional[str] = None) -> np.ndarray:
        assert self.lon_range is not None and self.lat_range is not None
        device = torch.device(device) if device else torch.device("cpu")
        keys = _hilbert_keys_from_coords(coords.astype(np.float64), self.num_bits, self.lon_range, self.lat_range)
        bits = self._bits_from_keys(keys, self.num_bits)
        out = np.zeros(bits.shape[0], dtype=np.float64)
        self.eval(); self.to(device)
        for s in range(0, bits.shape[0], batch_size):
            e = min(s + batch_size, bits.shape[0])
            xb = torch.from_numpy(bits[s:e]).to(device)
            with torch.no_grad():
                pred = self.forward(xb).cpu().numpy().ravel()
            out[s:e] = pred
        out = np.clip(out, 0.0, 1.0)
        return self.calibrator.transform(out)


class BinaryAttentionRegressor(nn.Module):
    """
    Lightweight Transformer-based regressor over binary Hilbert bits.
    - Uses BinaryAttentionLearnedIndexModel with reduced dimensions.
    - Removes final Sigmoid to avoid saturation; adds post-hoc affine calibration.
    """
    def __init__(
        self,
        num_bits: int = 32,
        d_model: int = 32,
        nhead: int = 2,
        num_encoder_layers: int = 1,
        dim_feedforward: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_bits = int(num_bits)
        # build model and remove final sigmoid
        self.model = BinaryAttentionLearnedIndexModel(
            num_bits=self.num_bits,
            d_model=int(d_model),
            nhead=int(nhead),
            num_encoder_layers=int(num_encoder_layers),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
        )
        if isinstance(self.model.output_head[-1], nn.Sigmoid):
            self.model.output_head[-1] = nn.Identity()
        self.calibrator = AffineCalibrator()
        self.lon_range: Optional[Tuple[float, float]] = None
        self.lat_range: Optional[Tuple[float, float]] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    @staticmethod
    def _bits_from_keys(keys: np.ndarray, num_bits: int) -> np.ndarray:
        bit_positions = np.arange(num_bits - 1, -1, -1, dtype=np.uint64)
        return ((keys[:, None].astype(np.uint64) >> bit_positions) & 1).astype(np.float32)

    def fit_on_coords(
        self,
        coords: np.ndarray,
        data_dir: Optional[str] = None,
        epochs: int = 50,
        batch_size: int = 8192,
        lr: float = 1e-3,
        device: Optional[str] = None,
        val_split: float = 0.1,
        patience: int = 10,
    ) -> "BinaryAttentionRegressor":
        device = torch.device(device) if device else (
            torch.device("mps") if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else (
                torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
            )
        )
        coords = np.asarray(coords, dtype=np.float64)
        self.lon_range, self.lat_range = _read_global_bounds(data_dir, coords)
        keys = _hilbert_keys_from_coords(coords, self.num_bits, self.lon_range, self.lat_range)
        targets = _normalized_ranks(keys).astype(np.float32)
        bits = self._bits_from_keys(keys, self.num_bits)

        # split
        n = bits.shape[0]
        idx = np.arange(n); np.random.default_rng(42).shuffle(idx)
        n_val = int(n * val_split)
        val_idx, train_idx = idx[:n_val], idx[n_val:]
        X_train = torch.from_numpy(bits[train_idx])
        y_train = torch.from_numpy(targets[train_idx].reshape(-1, 1))
        X_val = torch.from_numpy(bits[val_idx])
        y_val = torch.from_numpy(targets[val_idx].reshape(-1, 1))

        train_dl = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True
        )
        self.to(device)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.MSELoss(); best_val = float("inf"); best_state = None; no_improve = 0
        for ep in range(epochs):
            self.train()
            pbar = tqdm(train_dl, desc=f"BinaryAttentionRegressor epoch {ep+1}/{epochs}", dynamic_ncols=True, leave=False)
            for xb, yb in pbar:
                xb = xb.to(device); yb = yb.to(device)
                opt.zero_grad(); pred = self.forward(xb); loss = loss_fn(pred, yb); loss.backward(); opt.step()
                pbar.set_postfix(loss=float(loss.item()))
            self.eval()
            with torch.no_grad():
                val_pred = self.forward(X_val.to(device)).cpu().numpy().ravel()
                val_true = y_val.numpy().ravel(); val_pred = np.clip(val_pred, 0.0, 1.0)
                val_mse = float(np.mean((val_pred - val_true) ** 2))
            if val_mse < best_val - 1e-7:
                best_val = val_mse; best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}; no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience: break
        if best_state is not None:
            self.load_state_dict(best_state)
        with torch.no_grad():
            val_pred = self.forward(X_val.to(device)).cpu().numpy().ravel()
        self.calibrator.fit(np.clip(val_pred, 0.0, 1.0), y_val.numpy().ravel())
        return self

    def predict_on_coords(self, coords: np.ndarray, batch_size: int = 16384, device: Optional[str] = None) -> np.ndarray:
        assert self.lon_range is not None and self.lat_range is not None
        device = torch.device(device) if device else torch.device("cpu")
        keys = _hilbert_keys_from_coords(coords.astype(np.float64), self.num_bits, self.lon_range, self.lat_range)
        bits = self._bits_from_keys(keys, self.num_bits)
        out = np.zeros(bits.shape[0], dtype=np.float64)
        self.eval()
        self.to(device)
        for s in range(0, bits.shape[0], batch_size):
            e = min(s + batch_size, bits.shape[0])
            xb = torch.from_numpy(bits[s:e]).to(device)
            with torch.no_grad():
                pred = self.forward(xb).cpu().numpy().ravel()
            out[s:e] = pred
        out = np.clip(out, 0.0, 1.0)
        return self.calibrator.transform(out)


class BinaryAttentionRegressorPro(BinaryAttentionRegressor):
    """
    Pro version: larger Transformer (higher dim, more layers/heads, bigger FFN).
    Defaults:
    - d_model=128, nhead=4, num_encoder_layers=3, dim_feedforward=512
    """
    def __init__(
        self,
        num_bits: int = 32,
        d_model: int = 128,
        nhead: int = 4,
        num_encoder_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__(
            num_bits=num_bits,
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )


class MonotoneSplineCDFRegressor:
    """
    Monotone spline (piecewise-linear via isotonic regression) mapping from Hilbert keys to CDF.
    - Fits PAV on (key, cdf) pairs using global bounds.
    - Predicts by linear interpolation on the isotonic fit.
    """
    def __init__(self, num_bits: int = 32):
        self.num_bits = int(num_bits)
        self.lon_range: Optional[Tuple[float, float]] = None
        self.lat_range: Optional[Tuple[float, float]] = None
        self.keys_sorted: Optional[np.ndarray] = None
        self.cdf_iso: Optional[np.ndarray] = None

    def fit_on_coords(self, coords: np.ndarray, data_dir: Optional[str] = None) -> "MonotoneSplineCDFRegressor":
        coords = np.asarray(coords, dtype=np.float64)
        self.lon_range, self.lat_range = _read_global_bounds(data_dir, coords)
        keys = _hilbert_keys_from_coords(coords, self.num_bits, self.lon_range, self.lat_range).astype(np.float64)
        cdf = _normalized_ranks(keys)
        order = np.argsort(keys)
        x = keys[order]; y = cdf[order]
        # PAV
        y_iso = y.copy(); blocks = [[i] for i in range(len(y_iso))]; i = 0
        while i < len(blocks) - 1:
            avg_i = float(np.mean(y_iso[blocks[i]])); avg_j = float(np.mean(y_iso[blocks[i + 1]]))
            if avg_i > avg_j:
                blocks[i] = blocks[i] + blocks[i + 1]; del blocks[i + 1]
                mean_val = float(np.mean(y_iso[blocks[i]]))
                for idx in blocks[i]: y_iso[idx] = mean_val
                i = max(i - 1, 0)
            else: i += 1
        self.keys_sorted = x
        self.cdf_iso = y_iso
        return self

    def predict_on_coords(self, coords: np.ndarray) -> np.ndarray:
        assert self.keys_sorted is not None and self.cdf_iso is not None
        keys = _hilbert_keys_from_coords(coords.astype(np.float64), self.num_bits, self.lon_range, self.lat_range).astype(np.float64)
        preds = np.interp(keys, self.keys_sorted, self.cdf_iso, left=0.0, right=1.0)
        return np.clip(preds, 0.0, 1.0)


class OrdinalCDFRegressor(nn.Module):
    """
    Multi-threshold ordinal regression approximating the CDF.
    - Thresholds t_k are uniformly spaced in (0,1).
    - Train K sigmoid outputs with BCE; predict CDF as mean of P(y<=t_k).
    - Enforce monotonicity by cumulative max over thresholds at inference.
    """
    def __init__(self, num_thresholds: int = 256, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.num_thresholds = int(num_thresholds)
        self.thresholds = np.linspace(0.0, 1.0, self.num_thresholds, endpoint=False)[1:]  # exclude 0.0
        self.thresholds = self.thresholds.astype(np.float32)
        self.model = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, self.num_thresholds - 1)
        )
        self.lon_range: Optional[Tuple[float, float]] = None
        self.lat_range: Optional[Tuple[float, float]] = None
        self.num_bits: int = 32
        self.max_key: float = float((1 << self.num_bits) - 1)
        self.calibrator = AffineCalibrator()

    def fit_on_coords(self, coords: np.ndarray, data_dir: Optional[str] = None, epochs: int = 50, batch_size: int = 8192, lr: float = 1e-3, device: Optional[str] = None, val_split: float = 0.1, patience: int = 10) -> "OrdinalCDFRegressor":
        device = torch.device(device) if device else (torch.device("mps") if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")))
        coords = np.asarray(coords, dtype=np.float64)
        self.lon_range, self.lat_range = _read_global_bounds(data_dir, coords)
        keys = _hilbert_keys_from_coords(coords, self.num_bits, self.lon_range, self.lat_range)
        targets = _normalized_ranks(keys).astype(np.float32)
        norm_keys = (keys.astype(np.float64) / self.max_key).astype(np.float32)
        # labels: y_true <= t_k
        labels = (targets[:, None] <= self.thresholds[None, :]).astype(np.float32)
        # split
        n = norm_keys.shape[0]; idx = np.arange(n); np.random.default_rng(42).shuffle(idx)
        n_val = int(n * val_split); val_idx, train_idx = idx[:n_val], idx[n_val:]
        X_train = torch.from_numpy(norm_keys[train_idx].reshape(-1, 1)); Y_train = torch.from_numpy(labels[train_idx])
        X_val = torch.from_numpy(norm_keys[val_idx].reshape(-1, 1)); Y_val = torch.from_numpy(labels[val_idx])
        dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X_train, Y_train), batch_size=batch_size, shuffle=True)
        self.to(device)
        opt = torch.optim.Adam(self.parameters(), lr=lr); loss_fn = nn.BCEWithLogitsLoss()
        best_val = float("inf"); best_state = None; no_improve = 0
        for ep in range(epochs):
            self.train()
            pbar = tqdm(dl, desc=f"OrdinalCDFRegressor epoch {ep+1}/{epochs}", dynamic_ncols=True, leave=False)
            for xb, yb in pbar:
                xb = xb.to(device); yb = yb.to(device)
                opt.zero_grad(); logits = self.model(xb); loss = loss_fn(logits, yb); loss.backward(); opt.step()
                pbar.set_postfix(loss=float(loss.item()))
            # val
            self.eval();
            with torch.no_grad():
                logits = self.model(X_val.to(device)).cpu().numpy()
                probs = 1.0 / (1.0 + np.exp(-logits))
                # cumulative max to enforce monotone
                probs = np.maximum.accumulate(probs, axis=1)
                cdf_pred = probs.mean(axis=1)
                cdf_true = targets[val_idx]
                val_mse = float(np.mean((cdf_pred - cdf_true) ** 2))
            if val_mse < best_val - 1e-7:
                best_val = val_mse; best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}; no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience: break
        if best_state is not None: self.load_state_dict(best_state)
        # calibrate on val
        with torch.no_grad():
            logits = self.model(X_val.to(device)).cpu().numpy(); probs = 1.0 / (1.0 + np.exp(-logits)); probs = np.maximum.accumulate(probs, axis=1); cdf_pred = probs.mean(axis=1)
        self.calibrator.fit(cdf_pred, targets[val_idx])
        return self

    def predict_on_coords(self, coords: np.ndarray, batch_size: int = 16384, device: Optional[str] = None) -> np.ndarray:
        device = torch.device(device) if device else torch.device("cpu")
        keys = _hilbert_keys_from_coords(coords.astype(np.float64), self.num_bits, self.lon_range, self.lat_range)
        norm_keys = (keys.astype(np.float64) / self.max_key).astype(np.float32)
        out = np.zeros(norm_keys.shape[0], dtype=np.float64)
        self.eval(); self.to(device)
        for s in range(0, norm_keys.shape[0], batch_size):
            e = min(s + batch_size, norm_keys.shape[0])
            xb = torch.from_numpy(norm_keys[s:e].reshape(-1, 1)).to(device)
            with torch.no_grad():
                logits = self.model(xb).cpu().numpy(); probs = 1.0 / (1.0 + np.exp(-logits)); probs = np.maximum.accumulate(probs, axis=1); cdf_pred = probs.mean(axis=1)
            out[s:e] = cdf_pred
        out = np.clip(out, 0.0, 1.0)
        return self.calibrator.transform(out)


class RMIMoERegressor(nn.Module):
    """
    RMI-MoE: two-stage router + monotone experts on Hilbert keys.
    - Router: small MLP trained to predict quantile bucket ID.
    - Experts: per-bucket isotonic spline (piecewise linear) y ~ key.
    """
    def __init__(self, num_bits: int = 32, num_buckets: int = 32, hidden_dim: int = 32):
        super().__init__()
        self.num_bits = int(num_bits)
        self.num_buckets = int(num_buckets)
        self.router = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, self.num_buckets))
        self.lon_range: Optional[Tuple[float, float]] = None
        self.lat_range: Optional[Tuple[float, float]] = None
        self.max_key: float = float((1 << self.num_bits) - 1)
        # experts storage
        self.exp_keys: List[np.ndarray] = []
        self.exp_vals: List[np.ndarray] = []

    def _fit_isotonic(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        order = np.argsort(x)
        xs = x[order]; ys = y[order]
        y_iso = ys.copy(); blocks = [[i] for i in range(len(y_iso))]; i = 0
        while i < len(blocks) - 1:
            avg_i = float(np.mean(y_iso[blocks[i]])); avg_j = float(np.mean(y_iso[blocks[i + 1]]))
            if avg_i > avg_j:
                blocks[i] = blocks[i] + blocks[i + 1]; del blocks[i + 1]
                mv = float(np.mean(y_iso[blocks[i]]));
                for idx in blocks[i]: y_iso[idx] = mv
                i = max(i - 1, 0)
            else: i += 1
        return xs, y_iso

    def fit_on_coords(self, coords: np.ndarray, data_dir: Optional[str] = None, epochs: int = 50, batch_size: int = 8192, lr: float = 1e-3, device: Optional[str] = None, patience: int = 10) -> "RMIMoERegressor":
        device = torch.device(device) if device else (torch.device("mps") if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")))
        coords = np.asarray(coords, dtype=np.float64)
        self.lon_range, self.lat_range = _read_global_bounds(data_dir, coords)
        keys = _hilbert_keys_from_coords(coords, self.num_bits, self.lon_range, self.lat_range).astype(np.float64)
        targets = _normalized_ranks(keys).astype(np.float32)
        norm_keys = (keys / self.max_key).astype(np.float32)
        # bucket labels by quantiles
        q_edges = np.quantile(norm_keys, q=np.linspace(0.0, 1.0, self.num_buckets + 1))
        bucket_ids = np.clip(np.searchsorted(q_edges, norm_keys, side="right") - 1, 0, self.num_buckets - 1).astype(np.int64)
        # train router
        X = torch.from_numpy(norm_keys.reshape(-1, 1)); Y = torch.from_numpy(bucket_ids)
        dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X, Y), batch_size=batch_size, shuffle=True)
        self.to(device); opt = torch.optim.Adam(self.parameters(), lr=lr); loss_fn = nn.CrossEntropyLoss()
        for ep in range(epochs):
            self.train()
            pbar = tqdm(dl, desc=f"RMIMoERegressor epoch {ep+1}/{epochs}", dynamic_ncols=True, leave=False)
            for xb, yb in pbar:
                xb = xb.to(device); yb = yb.to(device)
                opt.zero_grad(); logits = self.router(xb); loss = loss_fn(logits, yb); loss.backward(); opt.step()
                pbar.set_postfix(loss=float(loss.item()))
        # fit experts
        self.exp_keys = []; self.exp_vals = []
        for b in range(self.num_buckets):
            mask = bucket_ids == b
            if not np.any(mask):
                self.exp_keys.append(np.array([0.0, 1.0], dtype=np.float64))
                self.exp_vals.append(np.array([0.0, 1.0], dtype=np.float64))
                continue
            xs, ys = self._fit_isotonic(keys[mask].astype(np.float64), targets[mask].astype(np.float64))
            self.exp_keys.append(xs)
            self.exp_vals.append(ys)
        return self

    def predict_on_coords(self, coords: np.ndarray, batch_size: int = 16384, device: Optional[str] = None) -> np.ndarray:
        device = torch.device(device) if device else torch.device("cpu")
        keys = _hilbert_keys_from_coords(coords.astype(np.float64), self.num_bits, self.lon_range, self.lat_range).astype(np.float64)
        norm_keys = (keys / self.max_key).astype(np.float32)
        out = np.zeros(norm_keys.shape[0], dtype=np.float64)
        self.eval(); self.to(device)
        for s in range(0, norm_keys.shape[0], batch_size):
            e = min(s + batch_size, norm_keys.shape[0])
            xb = torch.from_numpy(norm_keys[s:e].reshape(-1, 1)).to(device)
            with torch.no_grad():
                logits = self.router(xb); b_ids = torch.argmax(logits, dim=1).cpu().numpy()
            for i, b in enumerate(b_ids):
                xs = self.exp_keys[b]; ys = self.exp_vals[b]
                out[s + i] = float(np.interp(keys[s + i], xs, ys, left=0.0, right=1.0))
        return np.clip(out, 0.0, 1.0)


class AxisMonotoneZRegressor:
    """
    Independent monotone learning per axis + Z-order interleaving.
    - Fit isotonic f_x(x), f_y(y) on global data.
    - Quantize to integers and interleave bits to produce 1D key; normalize to [0,1].
    """
    def __init__(self, bits_per_dim: int = 16):
        self.bits_per_dim = int(bits_per_dim)
        self.fx = IsotonicCalibrator(); self.fy = IsotonicCalibrator()
        self.x_sorted: Optional[np.ndarray] = None
        self.y_sorted: Optional[np.ndarray] = None

    def fit_on_coords(self, coords: np.ndarray) -> "AxisMonotoneZRegressor":
        coords = np.asarray(coords, dtype=np.float64)
        x = coords[:, 0]; y = coords[:, 1]
        # empirical CDF per axis
        def _emp_cdf(vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            order = np.argsort(vals); sv = vals[order]; ranks = np.arange(1, len(vals) + 1, dtype=np.float64)
            q = ranks / (len(vals) + 1.0); return sv, q
        xv, xq = _emp_cdf(x); yv, yq = _emp_cdf(y)
        self.fx.x_sorted = xv; self.fx.y_iso = xq
        self.fy.x_sorted = yv; self.fy.y_iso = yq
        self.x_sorted = xv; self.y_sorted = yv
        return self

    def _interleave(self, xi: int, yi: int) -> int:
        k = 0
        for b in range(self.bits_per_dim):
            k |= ((xi >> b) & 1) << (2 * b)
            k |= ((yi >> b) & 1) << (2 * b + 1)
        return k

    def predict_on_coords(self, coords: np.ndarray) -> np.ndarray:
        coords = np.asarray(coords, dtype=np.float64)
        ex = self.fx.transform(coords[:, 0])
        ey = self.fy.transform(coords[:, 1])
        scale = (1 << self.bits_per_dim) - 1
        Xq = np.minimum((ex * scale + 0.5).astype(np.uint64), np.uint64(scale))
        Yq = np.minimum((ey * scale + 0.5).astype(np.uint64), np.uint64(scale))
        out = np.zeros(coords.shape[0], dtype=np.float64)
        for i in range(coords.shape[0]):
            out[i] = float(self._interleave(int(Xq[i]), int(Yq[i])))
        return out / float((1 << (2 * self.bits_per_dim)) - 1)


class HybridMLPResidualGBDT(HilbertMLPRegressor):
    """
    Hybrid: HilbertMLPRegressor + residual Gradient Boosting calibration.
    - If scikit-learn is not available, falls back to AffineCalibrator.
    """
    def __init__(self, num_bits: int = 32, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__(num_bits=num_bits, hidden_dim=hidden_dim, dropout=dropout)
        self._gbdt = None

    def fit_on_coords(self, coords: np.ndarray, data_dir: Optional[str] = None, epochs: int = 20, batch_size: int = 8192, lr: float = 1e-3, device: Optional[str] = None, val_split: float = 0.1) -> "HybridMLPResidualGBDT":
        super().fit_on_coords(coords, data_dir=data_dir, epochs=epochs, batch_size=batch_size, lr=lr, device=device, val_split=val_split)
        # residual calibration
        try:
            from sklearn.ensemble import GradientBoostingRegressor
        except ImportError:
            # stay with affine calibrator only
            return self
        keys = _hilbert_keys_from_coords(np.asarray(coords, dtype=np.float64), self.num_bits, self.lon_range, self.lat_range)
        norm_keys = (keys.astype(np.float64) / self.max_key).reshape(-1, 1)
        base_pred = self.predict_on_coords(coords)
        y_true = _normalized_ranks(keys)
        residual = (y_true - base_pred).astype(np.float64)
        gbr = GradientBoostingRegressor(max_depth=3, n_estimators=200, learning_rate=0.05)
        gbr.fit(norm_keys, residual)
        self._gbdt = gbr
        return self

    def predict_on_coords(self, coords: np.ndarray, batch_size: int = 16384, device: Optional[str] = None) -> np.ndarray:
        base = super().predict_on_coords(coords, batch_size=batch_size, device=device)
        if self._gbdt is None:
            return base
        keys = _hilbert_keys_from_coords(np.asarray(coords, dtype=np.float64), self.num_bits, self.lon_range, self.lat_range)
        norm_keys = (keys.astype(np.float64) / self.max_key).reshape(-1, 1)
        resid = self._gbdt.predict(norm_keys)
        out = np.clip(base + resid, 0.0, 1.0)
        return out
