
import logging
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from model.hbr_utils import BaseLocationBaseline, compute_coordinate_ranges, normalized_ranks

logger = logging.getLogger(__name__)

class ResidualNet(nn.Module):
    """
    A lightweight Neural Network to predict residual errors of the linear model.
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
    
    def forward(self, x):
        return self.net(x)


class GlobalResidualMLP(nn.Module):
    def __init__(self, num_buckets: int, hidden_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Tanh(),
        )
        self.num_buckets = num_buckets

    def forward(self, key_norm: torch.Tensor, bucket_id: torch.Tensor) -> torch.Tensor:
        bucket_norm = bucket_id.float() / self.num_buckets
        x = torch.cat([key_norm, bucket_norm], dim=1)
        return self.net(x) * 0.01


class SplitDecisionMLP(nn.Module):
    def __init__(self, input_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BinaryHBRBaseline(BaseLocationBaseline):
    """
    Hierarchical Binary Router (HBR): A structure-aware learned index for Hilbert Keys.
    
    Supports:
    1. Adaptive Recursion (Adaptive HBR) if `threshold` is set.
    2. Neural Residual Experts (Hybrid HBR) if `use_neural_residual` is True.
    """
    
    def __init__(self, num_bits=32, prefix_bits=10, hilbert=None, threshold=None, bit_offset=0,
                 use_neural_residual=False, fine_tune=False,
                 global_residual=False, global_residual_epochs=20, global_residual_hidden=32,
                 adaptive_threshold=False, adaptive_threshold_epochs=15,
                 adaptive_min_split_count: Optional[int] = None,
                 collect_fit_stats: bool = False):
        super().__init__()
        self.num_bits = num_bits
        self.prefix_bits = prefix_bits
        self.num_buckets = 1 << prefix_bits # 2^10 = 1024 buckets
        self.threshold = threshold
        self.bit_offset = bit_offset
        self.use_neural_residual = use_neural_residual
        self.fine_tune = fine_tune
        self.global_residual = global_residual
        self.global_residual_epochs = global_residual_epochs
        self.global_residual_hidden = global_residual_hidden
        self.adaptive_threshold = adaptive_threshold
        self.adaptive_threshold_epochs = adaptive_threshold_epochs
        self.adaptive_min_split_count = (
            int(adaptive_min_split_count) if adaptive_min_split_count is not None else None
        )
        self.collect_fit_stats = bool(collect_fit_stats)
        self.fit_stats: Dict[str, float] = {}

        # Experts: Slopes and Intercepts for each bucket
        # Stored as numpy arrays for fast CPU inference
        self.slopes = np.zeros(self.num_buckets, dtype=np.float64)
        self.intercepts = np.zeros(self.num_buckets, dtype=np.float64)

        # Neural Residuals
        self.residual_nets: Dict[int, ResidualNet] = {}

        # Global Residual MLP
        self.global_net: Optional[GlobalResidualMLP] = None

        # Adaptive Threshold MLP
        self.split_net: Optional[SplitDecisionMLP] = None
        
        # Bounds check (Optional, for safety)
        self.bucket_counts = np.zeros(self.num_buckets, dtype=np.int32)
        
        # Children for adaptive splitting
        self.children: Dict[int, BinaryHBRBaseline] = {}
        
        if hilbert:
            self.hilbert = hilbert
        else:
            self.hilbert = None
            
    def _get_bucket_id(self, keys: np.ndarray) -> np.ndarray:
        # Extract bits for this level
        shift = self.num_bits - self.bit_offset - self.prefix_bits
        if shift < 0:
            shift = 0 
        
        val = (keys.astype(np.uint64) >> np.uint64(shift))
        mask = (1 << self.prefix_bits) - 1
        return (val & np.uint64(mask)).astype(np.int32)

    def fit(self, coords: np.ndarray, ids=None, keys=None, ranks=None):
        fit_start = time.perf_counter()
        self.fit_stats = {}
        if self.adaptive_threshold:
            out = self._fit_adaptive(coords, ids, keys, ranks)
        else:
            out = self._fit_fixed(coords, ids, keys, ranks)
        if self.collect_fit_stats:
            self.fit_stats["total_fit_seconds"] = float(time.perf_counter() - fit_start)
        return out

    @staticmethod
    def _linear_fit(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        if len(x) < 2:
            return 0.0, float(y[0]) if len(y) > 0 else 0.0
        x_mean = float(np.mean(x))
        y_mean = float(np.mean(y))
        dx = x - x_mean
        dy = y - y_mean
        den = float(np.dot(dx, dx))
        if den < 1e-12:
            return 0.0, y_mean
        alpha = float(np.dot(dx, dy)) / den
        beta = y_mean - alpha * x_mean
        return alpha, beta

    def _extract_bucket_features(self, X_local, b_id, count, next_offset, slope, intercept,
                                  start_idx: int, end_idx: int,
                                  bucket_linear_mae: float = 0.0,
                                  bucket_linear_p95: float = 0.0):
        x_min, x_max = X_local.min(), X_local.max()
        key_span = float(x_max - x_min)
        key_norm_span = key_span / max(self._global_key_range, 1.0)

        bits_left = max(self.num_bits - next_offset, 0) / max(self.num_bits, 1)
        bucket_norm = float(b_id) / max(self.num_buckets, 1)
        count_log = np.log1p(float(count)) / 20.0
        count_norm = float(count) / max(self._max_bucket_count, 1.0)

        if count > 1:
            r2 = float(self._compute_r2(X_local, self._local_ranks[start_idx:end_idx], slope, intercept))
        else:
            r2 = 0.0

        return np.array(
            [
                bucket_norm,
                count_log,
                count_norm,
                r2,
                key_norm_span,
                bits_left,
                bucket_linear_mae,
                bucket_linear_p95,
            ],
                        dtype=np.float32)

    def _compute_r2(self, x, y, slope, intercept):
        preds = slope * x + intercept
        ss_res = np.sum((y - preds) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1.0 - ss_res / max(ss_tot, 1e-12)

    @staticmethod
    def _compute_error_stats(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
        if len(y_true) == 0:
            return 0.0, 0.0
        abs_err = np.abs(y_true - y_pred)
        mae = float(np.mean(abs_err))
        p95 = float(np.percentile(abs_err, 95)) if len(abs_err) > 1 else mae
        return mae, p95

    @staticmethod
    def _split_improves(parent_mae: float, child_mae: float, parent_p95: float, child_p95: float) -> bool:
        mae_gain = float(parent_mae - child_mae)
        p95_gain = float(parent_p95 - child_p95)
        weighted_gain = 0.7 * mae_gain + 0.3 * p95_gain
        min_gain = max(1e-6, 0.10 * max(parent_mae, 1e-6))
        return weighted_gain > min_gain and child_mae < parent_mae

    def _adaptive_min_split_count(self) -> int:
        if self.adaptive_min_split_count is not None:
            return max(int(self.adaptive_min_split_count), 1)
        if self.threshold is None:
            return 32
        return max(32, min(int(self.threshold), 64))

    def _fit_fixed(self, coords: np.ndarray, ids=None, keys=None, ranks=None):
        phase_start = time.perf_counter()
        if keys is None:
            if self.hilbert is None:
                from utils.hilbert_encoder import HilbertEncoder
                lon_range, lat_range = compute_coordinate_ranges(coords)
                self.hilbert = HilbertEncoder(self.num_bits, lon_range, lat_range, validate_inputs=False)

            keys = self.hilbert.encode_batch(coords).astype(np.float64)
            N = len(keys)

            sorted_idx = np.argsort(keys, kind="mergesort")
            sorted_keys = keys[sorted_idx]
            sorted_ranks = normalized_ranks(keys.astype(np.float64))[sorted_idx]
        else:
            sorted_keys = keys
            sorted_ranks = ranks
            N = len(keys)
        if self.collect_fit_stats:
            self.fit_stats["encode_sort_seconds"] = float(time.perf_counter() - phase_start)

        if N == 0:
            return self

        fit_linear_start = time.perf_counter()
        bucket_ids = self._get_bucket_id(sorted_keys)
        unique_buckets, start_indices = np.unique(bucket_ids, return_index=True)
        end_indices = np.append(start_indices[1:], N)

        for i, b_id in enumerate(unique_buckets):
            start = start_indices[i]
            end = end_indices[i]
            X_local = sorted_keys[start:end]
            Y_local = sorted_ranks[start:end]
            count = end - start
            self.bucket_counts[b_id] = count

            slope, intercept = self._linear_fit(X_local, Y_local)
            self.slopes[b_id] = slope
            self.intercepts[b_id] = intercept

            split = False
            if self.threshold is not None and count > self.threshold:
                next_offset = self.bit_offset + self.prefix_bits
                if next_offset + self.prefix_bits <= self.num_bits:
                    split = True
                    child = BinaryHBRBaseline(
                        num_bits=self.num_bits, prefix_bits=self.prefix_bits, hilbert=self.hilbert,
                        threshold=self.threshold, bit_offset=next_offset,
                        use_neural_residual=self.use_neural_residual, fine_tune=self.fine_tune
                    )
                    child.fit(None, keys=X_local, ranks=Y_local)
                    self.children[b_id] = child

            if not split and self.use_neural_residual and count > 10:
                linear_preds = slope * X_local + intercept
                residuals = Y_local - linear_preds
                x_min = X_local.min()
                x_range = max(float(X_local.max() - x_min), 1e-9)
                X_norm = (X_local - x_min) / x_range
                net = ResidualNet()
                opt = torch.optim.Adam(net.parameters(), lr=0.01)
                loss_fn = nn.MSELoss()
                x_t = torch.tensor(X_norm.reshape(-1, 1), dtype=torch.float32)
                y_t = torch.tensor(residuals.reshape(-1, 1), dtype=torch.float32)
                for _ in range(50):
                    opt.zero_grad(); loss = loss_fn(net(x_t), y_t); loss.backward(); opt.step()
                self.residual_nets[b_id] = {'net': net, 'min': x_min, 'range': x_range}
        if self.collect_fit_stats:
            self.fit_stats["fit_main_seconds"] = float(time.perf_counter() - fit_linear_start)

        self._trained = True
        return self

    def _fit_adaptive(self, coords: np.ndarray, ids=None, keys=None, ranks=None):
        encode_sort_start = time.perf_counter()
        if keys is None:
            if self.hilbert is None:
                from utils.hilbert_encoder import HilbertEncoder
                lon_range, lat_range = compute_coordinate_ranges(coords)
                self.hilbert = HilbertEncoder(self.num_bits, lon_range, lat_range, validate_inputs=False)

            keys = self.hilbert.encode_batch(coords).astype(np.float64)
            N = len(keys)
            sorted_idx = np.argsort(keys, kind="mergesort")
            sorted_keys = keys[sorted_idx]
            self._global_key_range = float(sorted_keys.max() - sorted_keys.min())
            sorted_ranks = normalized_ranks(keys.astype(np.float64))[sorted_idx]
        else:
            sorted_keys = keys
            sorted_ranks = ranks
            N = len(keys)
            self._global_key_range = float(sorted_keys.max() - sorted_keys.min())
        if self.collect_fit_stats:
            self.fit_stats["encode_sort_seconds"] = float(time.perf_counter() - encode_sort_start)

        if N == 0:
            return self

        first_pass_start = time.perf_counter()
        self._local_ranks = sorted_ranks
        bucket_ids = self._get_bucket_id(sorted_keys)
        unique_buckets, start_indices = np.unique(bucket_ids, return_index=True)
        end_indices = np.append(start_indices[1:], N)

        bucket_features, bucket_labels = [], []
        self._ref_children = {}
        self._max_bucket_count = float(max(count for _, count in zip(unique_buckets, (end_indices - start_indices))))

        for i, b_id in enumerate(unique_buckets):
            start = start_indices[i]
            end = end_indices[i]
            X_local = sorted_keys[start:end]
            Y_local = sorted_ranks[start:end]
            count = end - start
            self.bucket_counts[b_id] = count

            slope, intercept = self._linear_fit(X_local, Y_local)
            self.slopes[b_id] = slope
            self.intercepts[b_id] = intercept

            next_offset = self.bit_offset + self.prefix_bits
            has_bits = next_offset + self.prefix_bits <= self.num_bits

            parent_preds = slope * X_local + intercept
            parent_mae, parent_p95 = self._compute_error_stats(Y_local, parent_preds)
            split = False

            min_split_count = self._adaptive_min_split_count()
            if has_bits and count > min_split_count:
                child = BinaryHBRBaseline(
                    num_bits=self.num_bits, prefix_bits=self.prefix_bits, hilbert=self.hilbert,
                    threshold=self.threshold, bit_offset=next_offset,
                    use_neural_residual=False, fine_tune=False
                )
                child.fit(None, keys=X_local, ranks=Y_local)
                child_preds = child.predict(None, keys=X_local)
                child_mae, child_p95 = self._compute_error_stats(Y_local, child_preds)
                split = self._split_improves(parent_mae, child_mae, parent_p95, child_p95)
                if split:
                    self._ref_children[b_id] = child

            feat = self._extract_bucket_features(
                X_local,
                b_id,
                count,
                next_offset,
                slope,
                intercept,
                start,
                end,
                bucket_linear_mae=parent_mae,
                bucket_linear_p95=parent_p95,
            )
            bucket_features.append(feat)
            bucket_labels.append(1 if split else 0)
        if self.collect_fit_stats:
            self.fit_stats["first_pass_seconds"] = float(time.perf_counter() - first_pass_start)

        split_net_start = time.perf_counter()
        if len(bucket_features) > 1:
            X_train = np.stack(bucket_features)
            y_train = np.array(bucket_labels, dtype=np.float32)
            self.split_net = SplitDecisionMLP(input_dim=X_train.shape[1])
            opt = torch.optim.Adam(self.split_net.parameters(), lr=0.005)
            loss_fn = nn.BCELoss()
            x_t = torch.tensor(X_train, dtype=torch.float32)
            y_t = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
            for _ in range(self.adaptive_threshold_epochs):
                opt.zero_grad()
                loss = loss_fn(self.split_net(x_t), y_t)
                loss.backward()
                opt.step()
        if self.collect_fit_stats:
            self.fit_stats["split_net_train_seconds"] = float(time.perf_counter() - split_net_start)

        rebuild_start = time.perf_counter()
        if self.split_net is not None:
            self._rebuild_tree_with_mlp(
                unique_buckets, start_indices, end_indices,
                sorted_keys, sorted_ranks
            )
        else:
            self.children = dict(self._ref_children)
        if self.collect_fit_stats:
            self.fit_stats["rebuild_seconds"] = float(time.perf_counter() - rebuild_start)
            self.fit_stats["num_root_buckets"] = float(len(unique_buckets))
            self.fit_stats["num_children"] = float(len(self.children))

        self._trained = True
        return self

    def _rebuild_tree_with_mlp(self, unique_buckets, start_indices, end_indices, sorted_keys, sorted_ranks):
        self._bucket_slopes_intercepts = {}
        for i, b_id in enumerate(unique_buckets):
            start, end = start_indices[i], end_indices[i]
            X_local = sorted_keys[start:end]
            Y_local = sorted_ranks[start:end]
            count = end - start
            slope, intercept = self._linear_fit(X_local, Y_local)
            self._bucket_slopes_intercepts[b_id] = (slope, intercept)

            next_offset = self.bit_offset + self.prefix_bits
            has_bits = next_offset + self.prefix_bits <= self.num_bits

            min_split_count = self._adaptive_min_split_count()
            if self.split_net is not None and has_bits and count > min_split_count:
                parent_preds = slope * X_local + intercept
                parent_mae, parent_p95 = self._compute_error_stats(Y_local, parent_preds)
                feat = self._extract_bucket_features(X_local, b_id, count, next_offset,
                                                    slope, intercept, start, end,
                                                    bucket_linear_mae=parent_mae,
                                                    bucket_linear_p95=parent_p95)
                with torch.no_grad():
                    prob = float(self.split_net(torch.tensor(feat.reshape(1, -1), dtype=torch.float32))[0, 0].item())
                should_split = prob > 0.5
            else:
                should_split = False

            if should_split:
                child = BinaryHBRBaseline(
                    num_bits=self.num_bits, prefix_bits=self.prefix_bits, hilbert=self.hilbert,
                    threshold=self.threshold, bit_offset=next_offset,
                    use_neural_residual=False, fine_tune=False,
                    adaptive_threshold=True,
                    adaptive_threshold_epochs=self.adaptive_threshold_epochs,
                )
                child.fit(None, keys=X_local, ranks=Y_local)
                self.children[b_id] = child

    def predict(self, coords: np.ndarray, keys=None) -> np.ndarray:
        # 1. Encode
        if keys is None:
            keys = self.hilbert.encode_batch(coords).astype(np.float64)
        
        # 2. Route (Bit Shift)
        bucket_ids = self._get_bucket_id(keys)
        
        # 3. Predict (Linear Look-up)
        # Vectorized lookup
        s = self.slopes[bucket_ids]
        i = self.intercepts[bucket_ids]
        
        preds = s * keys + i
        
        if self.global_residual and self.global_net is not None:
            key_min = keys.min()
            key_max = keys.max()
            key_range = max(float(key_max) - float(key_min), 1.0)
            key_norm = (keys.astype(np.float64) - float(key_min)) / key_range
            bucket_ids_int = bucket_ids.astype(np.int32)

            with torch.no_grad():
                x_k = torch.tensor(key_norm.reshape(-1, 1), dtype=torch.float32)
                x_b = torch.tensor(bucket_ids_int.reshape(-1, 1), dtype=torch.float32)
                res_pred = self.global_net(x_k, x_b).numpy().flatten()
            preds += res_pred

        # Old per-bucket residual (keep for backward compat)
        if self.use_neural_residual and self.residual_nets:
            unique_b_ids = np.unique(bucket_ids)
            for b_id in unique_b_ids:
                if b_id in self.residual_nets:
                    mask = (bucket_ids == b_id)
                    keys_local = keys[mask]

                    expert = self.residual_nets[b_id]
                    net = expert['net']
                    x_min = expert['min']
                    x_range = expert['range']

                    keys_norm = (keys_local - x_min) / x_range

                    with torch.no_grad():
                        x_tensor = torch.tensor(keys_norm.reshape(-1, 1), dtype=torch.float32)
                        res_pred = net(x_tensor).numpy().flatten()

                    preds[mask] += res_pred

        # 5. Refine with children
        if self.children:
            for b_id, child in self.children.items():
                # Find points in this bucket
                mask = (bucket_ids == b_id)
                if np.any(mask):
                    # Recursive prediction
                    preds[mask] = child.predict(None, keys=keys[mask])
        
        return np.clip(preds, 0.0, 1.0)

    def predict_key_scalar(self, key: int | float) -> float:
        """Predict one key by following only its routed child at each level."""
        key_value = float(key)
        key_array = np.asarray([key_value], dtype=np.float64)
        bucket_id = int(self._get_bucket_id(key_array)[0])
        prediction = float(self.slopes[bucket_id] * key_value + self.intercepts[bucket_id])

        if self.global_residual and self.global_net is not None:
            with torch.no_grad():
                key_tensor = torch.zeros((1, 1), dtype=torch.float32)
                bucket_tensor = torch.tensor([[bucket_id]], dtype=torch.float32)
                prediction += float(self.global_net(key_tensor, bucket_tensor)[0, 0].item())

        if self.use_neural_residual and bucket_id in self.residual_nets:
            expert = self.residual_nets[bucket_id]
            normalized = (key_value - expert["min"]) / expert["range"]
            with torch.no_grad():
                value = torch.tensor([[normalized]], dtype=torch.float32)
                prediction += float(expert["net"](value)[0, 0].item())

        child = self.children.get(bucket_id)
        if child is not None:
            prediction = child.predict_key_scalar(key_value)
        return float(np.clip(prediction, 0.0, 1.0))
