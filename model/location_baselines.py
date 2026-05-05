"""
Location embedding baselines for learned-index experiments.

This module provides a suite of baseline models that map 2D centroids to
scalar positions suitable for 1D lookup structures, as well as 2D learned
index structures. Each baseline exposes a consistent interface:

- ``fit(coords, ids)`` trains the model on coordinate/id pairs.
- ``predict(coords)`` generates normalized CDF estimates in ``[0, 1]``.
- ``build_index()`` returns a simple sorted array index that emulates a B-Tree.

All implementations are designed to run on CPU and avoid heavy dependencies.
Where external packages (e.g. scikit-learn, umap-learn) are useful, the module
degrades gracefully and emits descriptive errors if they are missing.
"""

from __future__ import annotations

import json
import math
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from model.location_embedding import BinaryAttentionLearnedIndexModel, PositionalEncoding, AffineCalibrator, IsotonicCalibrator
from utils.hilbert_encoder import HilbertEncoder
import warnings
try:
    from numpy import RankWarning as _RankWarning
except Exception:
    try:
        from numpy.lib.polynomial import RankWarning as _RankWarning
    except Exception:
        class _RankWarning(Warning):
            pass

try:
    from tqdm import tqdm  # type: ignore

    _TQDM_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    tqdm = None
    _TQDM_AVAILABLE = False


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def load_centroids(
    data_dir: Path,
    splits: Sequence[str] = ("train", "val", "test"),
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, List[str]]:
    """
    Load centroid coordinates and object IDs from the GeoIndex JSONL datasets.

    Args:
        data_dir: Directory containing ``train/val/test.jsonl`` files.
        splits: Dataset splits to include.
        max_samples: Optional cap on the number of loaded samples. When set,
            coordinates are randomly subsampled with the provided seed.
        seed: RNG seed for reproducible subsampling.

    Returns:
        coords: ``(N, 2)`` array of centroids.
        ids:    List of corresponding object IDs.
    """
    coords: List[List[float]] = []
    ids: List[str] = []
    rng = np.random.default_rng(seed)
    seen = 0

    for split in splits:
        data_path = data_dir / f"{split}.jsonl"
        if not data_path.exists():
            continue

        with data_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                centroid = record.get("centroid")
                record_id = record.get("id")

                if centroid is None or record_id is None:
                    continue

                seen += 1
                if max_samples is None:
                    coords.append(centroid)
                    ids.append(record_id)
                    continue

                if len(coords) < max_samples:
                    coords.append(centroid)
                    ids.append(record_id)
                    continue

                replace_idx = int(rng.integers(0, seen))
                if replace_idx < max_samples:
                    coords[replace_idx] = centroid
                    ids[replace_idx] = record_id

    coords_array = np.asarray(coords, dtype=np.float64)
    return coords_array, ids


def compute_coordinate_ranges(
    coords: np.ndarray,
    padding_ratio: float = 1e-5,
    min_padding: Optional[float] = None,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    Estimate longitude/latitude ranges with configurable padding.
    """
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) coordinates, got {coords.shape}")

    min_x = float(coords[:, 0].min())
    max_x = float(coords[:, 0].max())
    min_y = float(coords[:, 1].min())
    max_y = float(coords[:, 1].max())

    span_x = max_x - min_x
    span_y = max_y - min_y
    reference_span = max(span_x, span_y, 1.0)
    base_padding = float(min_padding) if min_padding is not None else max(reference_span * 1e-6, 1e-9)
    pad_x = max(base_padding, span_x * padding_ratio) if span_x > 0 else base_padding
    pad_y = max(base_padding, span_y * padding_ratio) if span_y > 0 else base_padding

    lon_range = (min_x - pad_x, max_x + pad_x)
    lat_range = (min_y - pad_y, max_y + pad_y)
    return lon_range, lat_range


def resolve_torch_device(device: Optional[str] = None) -> torch.device:
    """
    Resolve a user-facing device hint into a concrete torch device.

    ``auto`` prefers CUDA, then MPS, then CPU. Other strings are passed through
    to ``torch.device`` unchanged.
    """
    if device is None:
        device_name = "auto"
    else:
        device_name = str(device).strip().lower()

    if device_name in {"", "auto"}:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    return torch.device(device)


def compute_hilbert_keys(
    coords: np.ndarray,
    num_bits: int = 32,
    lon_range: Optional[Tuple[float, float]] = None,
    lat_range: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """
    Encode coordinates into Hilbert keys using dataset-aware bounds.

    Args:
        coords: ``(N, 2)`` array of ``[x, y]`` coordinates.
        num_bits: Hilbert precision (must be even).
        lon_range: Optional min/max bounds for the first coordinate.
        lat_range: Optional min/max bounds for the second coordinate.

    Returns:
        ``(N,)`` array of unsigned Hilbert keys.
    """
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) coordinates, got {coords.shape}")

    if lon_range is None:
        lon_range, _ = compute_coordinate_ranges(coords)

    if lat_range is None:
        _, lat_range = compute_coordinate_ranges(coords)

    encoder = HilbertEncoder(
        num_bits=num_bits,
        lon_range=lon_range,
        lat_range=lat_range,
        validate_inputs=False,
    )

    return encoder.encode_batch(coords)


def normalized_ranks(values: np.ndarray) -> np.ndarray:
    """
    Compute tie-aware normalized ranks in (0, 1) using average ranking.
    """
    if values.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {values.shape}")

    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    n = len(values)
    ranks = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1)
        cdf_value = (avg_rank + 1.0) / (n + 1.0)
        ranks[order[i:j]] = cdf_value
        i = j

    return ranks


def deduplicate_monotonic_series(
    keys: np.ndarray,
    values: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate duplicate keys by averaging associated values.
    """
    keys = np.asarray(keys)
    values = np.asarray(values)

    if keys.ndim != 1 or values.ndim != 1:
        raise ValueError("keys and values must be 1D arrays")

    if len(keys) != len(values):
        raise ValueError("keys and values must have the same length")

    if len(keys) == 0:
        return keys, values, np.array([], dtype=np.int64)

    unique_keys, inverse_indices = np.unique(keys, return_inverse=True)
    counts = np.bincount(inverse_indices)
    value_sum = np.bincount(inverse_indices, weights=values)
    unique_values = value_sum / np.maximum(counts, 1)

    return unique_keys, unique_values, counts


def empirical_cdf(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build an empirical CDF lookup table for monotonic interpolation.

    Args:
        values: 1D array of samples.

    Returns:
        sorted_values: Sorted copy of ``values``.
        quantiles:     Rank-based quantiles in ``[0, 1]``.
    """
    if values.ndim != 1:
        raise ValueError(f"CDF expects 1D input, got shape {values.shape}")

    order = np.argsort(values)
    sorted_values = values[order]
    ranks = np.arange(1, len(values) + 1, dtype=np.float64)
    quantiles = ranks / (len(values) + 1.0)

    return sorted_values, quantiles


def interpolate_cdf(
    lookup_values: np.ndarray,
    lookup_quantiles: np.ndarray,
    query: np.ndarray,
) -> np.ndarray:
    """
    Evaluate the empirical CDF by linear interpolation.

    Args:
        lookup_values: Sorted support values.
        lookup_quantiles: Corresponding quantiles.
        query: Values to evaluate (any shape).

    Returns:
        Array of quantiles matching ``query``'s shape.
    """
    flat_query = np.asarray(query, dtype=np.float64).ravel()
    interp = np.interp(
        flat_query,
        lookup_values,
        lookup_quantiles,
        left=0.0,
        right=1.0,
    )
    return interp.reshape(np.shape(query))


def hilbert_keys_to_binary(hilbert_keys: np.ndarray, num_bits: int) -> np.ndarray:
    """
    Convert Hilbert keys to binary representation (MSB-first).
    """
    keys = np.asarray(hilbert_keys, dtype=np.uint64)
    bit_positions = np.arange(num_bits - 1, -1, -1, dtype=np.uint64)
    bits = ((keys[:, None] >> bit_positions) & 1).astype(np.float32)
    return bits


def train_with_progress(
    model: torch.nn.Module,
    dataloader: DataLoader,
    epochs: int,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    show_progress: bool,
    description: str,
    patience: Optional[int] = None,
) -> None:
    """
    Generic training loop with optional tqdm progress or logging fallbacks.
    """
    model.train()
    total_batches = len(dataloader)

    best_loss = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    epochs_without_improve = 0

    for epoch in range(epochs):
        epoch_loss = 0.0
        seen_samples = 0
        running_loss = 0.0
        running_samples = 0

        if show_progress and _TQDM_AVAILABLE:
            iterator = tqdm(
                dataloader,
                desc=f"{description} {epoch + 1}/{epochs}",
                leave=False,
                unit="batch",
                dynamic_ncols=True,
            )
        else:
            iterator = dataloader

        for batch_idx, (batch_x, batch_y) in enumerate(iterator):
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()

            batch_size = batch_x.size(0)
            epoch_loss += float(loss.item()) * batch_size
            seen_samples += batch_size
            running_loss += float(loss.item()) * batch_size
            running_samples += batch_size

            if show_progress and _TQDM_AVAILABLE:
                iterator.set_postfix(
                    loss=running_loss / max(running_samples, 1),
                    refresh=False,
                )

            if show_progress and not _TQDM_AVAILABLE and total_batches > 0:
                step = max(1, total_batches // 5)
                if (batch_idx + 1) % step == 0 or (batch_idx + 1) == total_batches:
                    logging.info(
                        "%s epoch %d/%d progress %.0f%%",
                        description,
                        epoch + 1,
                        epochs,
                        (batch_idx + 1) / total_batches * 100.0,
                    )


        if show_progress and _TQDM_AVAILABLE:
            iterator.close()

        avg_loss = epoch_loss / max(seen_samples, 1)
        logging.debug(
            "%s epoch %d/%d average loss %.6f",
            description,
            epoch + 1,
            epochs,
            avg_loss,
        )

        if patience is not None:
            if avg_loss < best_loss - 1e-6:
                best_loss = avg_loss
                epochs_without_improve = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                epochs_without_improve += 1
                if epochs_without_improve >= patience:
                    logging.info(
                        "%s early stopping at epoch %d/%d (best loss %.6f)",
                        description,
                        epoch + 1,
                        epochs,
                        best_loss,
                    )
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

def safe_linear_fit(
    x: np.ndarray,
    y: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Perform a numerically stable linear regression y = slope * x + intercept.

    Falls back to mean-only model when variance collapses or fitting fails.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    if x.size == 0:
        return 0.0, 0.0

    span = float(x.max() - x.min())
    if span < 1e-12:
        if weights is not None:
            total_weight = float(np.sum(weights))
            mean_value = float(np.sum(y * weights) / max(total_weight, 1e-12))
        else:
            mean_value = float(y.mean())
        return 0.0, mean_value

    w = None
    if weights is not None:
        w = np.sqrt(np.maximum(weights, 1e-12))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", _RankWarning)
        try:
            if w is not None:
                slope, intercept = np.polyfit(x, y, deg=1, w=w)
            else:
                slope, intercept = np.polyfit(x, y, deg=1)
        except TypeError:
            # Older NumPy without 'w' support
            slope, intercept = np.polyfit(x, y, deg=1)
        except (np.linalg.LinAlgError, ValueError):
            if weights is not None:
                total_weight = float(np.sum(weights))
                mean_value = float(np.sum(y * weights) / max(total_weight, 1e-12))
            else:
                mean_value = float(y.mean())
            return 0.0, mean_value

    if not np.isfinite(slope) or not np.isfinite(intercept):
        if weights is not None:
            total_weight = float(np.sum(weights))
            mean_value = float(np.sum(y * weights) / max(total_weight, 1e-12))
        else:
            mean_value = float(y.mean())
        return 0.0, mean_value

    return float(slope), float(intercept)


# ---------------------------------------------------------------------------
# Lightweight B-Tree surrogate
# ---------------------------------------------------------------------------


@dataclass
class BTreeIndex:
    """
    Minimal sorted-array index that plays the role of a B-Tree for experiments.

    The structure stores keys in ascending order alongside their IDs and
    provides binary-search based lookups.
    """

    keys: np.ndarray
    ids: List[str]

    def query(self, key: float, k: int = 1) -> List[Tuple[str, float]]:
        """
        Retrieve the ``k`` closest entries to ``key``.
        """
        if k <= 0:
            return []

        keys = self.keys
        pos = int(np.searchsorted(keys, key))

        candidates: List[Tuple[str, float]] = []
        left = pos - 1
        right = pos

        while (left >= 0 or right < len(keys)) and len(candidates) < k:
            left_dist = (
                float(abs(keys[left] - key)) if left >= 0 else float("inf")
            )
            right_dist = (
                float(abs(keys[right] - key)) if right < len(keys) else float("inf")
            )

            if left_dist <= right_dist:
                candidates.append((self.ids[left], left_dist))
                left -= 1
            else:
                candidates.append((self.ids[right], right_dist))
                right += 1

        return candidates


def build_btree_index(keys: np.ndarray, ids: Sequence[str]) -> BTreeIndex:
    """
    Construct a ``BTreeIndex`` from arbitrary key/id pairs.
    """
    order = np.argsort(keys)
    sorted_keys = np.asarray(keys, dtype=np.float64)[order]
    sorted_ids = [ids[i] for i in order]
    return BTreeIndex(sorted_keys, sorted_ids)


# ---------------------------------------------------------------------------
# Base estimator
# ---------------------------------------------------------------------------


class BaseLocationBaseline:
    """
    Base class providing shared utilities for location baselines.
    """

    def __init__(self):
        self._trained = False
        self._current_index: Optional[BTreeIndex] = None

    @property
    def is_trained(self) -> bool:
        return self._trained

    def fit(self, coords: np.ndarray, ids: Sequence[str]) -> "BaseLocationBaseline":
        raise NotImplementedError

    def predict(self, coords: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def build_index(self, coords: np.ndarray, ids: Sequence[str]) -> BTreeIndex:
        """
        Convenience method: predict CDF positions and build a sorted index.
        """
        if not self.is_trained:
            raise RuntimeError("Model must be fitted before building index")

        positions = self.predict(coords)
        self._current_index = build_btree_index(positions, ids)
        return self._current_index

    def current_index(self) -> Optional[BTreeIndex]:
        return self._current_index


# ---------------------------------------------------------------------------
# 1D Hilbert-key baselines
# ---------------------------------------------------------------------------


class HilbertRMI(BaseLocationBaseline):
    """
    Recursive Model Index baseline using two-stage polynomial regressors.
    """

    def __init__(self, num_buckets: int = 64, router_degree: int = 2, num_bits: int = 32):
        super().__init__()
        if num_buckets <= 0:
            raise ValueError("num_buckets must be positive")

        if num_bits <= 0:
            raise ValueError("num_bits must be positive")

        self.num_buckets = int(num_buckets)
        self.router_degree = int(router_degree)
        self.num_bits = int(num_bits)
        self.lon_range: Optional[Tuple[float, float]] = None
        self.lat_range: Optional[Tuple[float, float]] = None
        self.router_coeffs: Optional[np.ndarray] = None
        self.bucket_slopes: List[float] = []
        self.bucket_intercepts: List[float] = []

    def fit(self, coords: np.ndarray, ids: Sequence[str]) -> "HilbertRMI":
        self.lon_range, self.lat_range = compute_coordinate_ranges(coords)
        hilbert_keys = compute_hilbert_keys(
            coords,
            num_bits=self.num_bits,
            lon_range=self.lon_range,
            lat_range=self.lat_range,
        )

        cdf_targets = normalized_ranks(hilbert_keys)
        sorted_idx = np.argsort(hilbert_keys)
        keys_sorted = hilbert_keys[sorted_idx].astype(np.float64)
        cdf_sorted = cdf_targets[sorted_idx]

        unique_keys, unique_cdf, counts = deduplicate_monotonic_series(keys_sorted, cdf_sorted)
        keys_dedup = unique_keys.astype(np.float64)
        cdf_dedup = unique_cdf.astype(np.float64)
        weight = counts.astype(np.float64)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", _RankWarning)
            coeffs = np.polyfit(keys_dedup, cdf_dedup, deg=self.router_degree, w=np.sqrt(np.maximum(weight, 1e-12)))
        self.router_coeffs = coeffs

        bucket_ids = np.clip(
            (np.polyval(coeffs, keys_dedup) * self.num_buckets).astype(int),
            0,
            self.num_buckets - 1,
        )

        slopes = np.zeros(self.num_buckets, dtype=np.float64)
        intercepts = np.zeros(self.num_buckets, dtype=np.float64)

        global_slope, global_intercept = safe_linear_fit(keys_dedup, cdf_dedup, weights=weight)

        for bucket in range(self.num_buckets):
            mask = bucket_ids == bucket
            if not np.any(mask):
                slopes[bucket], intercepts[bucket] = global_slope, global_intercept
                continue

            bucket_keys = keys_dedup[mask]
            bucket_pos = cdf_dedup[mask]
            bucket_weights = weight[mask]

            if len(bucket_keys) == 1:
                slopes[bucket] = global_slope
                intercepts[bucket] = bucket_pos[0] - slopes[bucket] * bucket_keys[0]
            else:
                slope, intercept = safe_linear_fit(bucket_keys, bucket_pos, weights=bucket_weights)
                slopes[bucket] = slope
                intercepts[bucket] = intercept

        self.bucket_slopes = slopes.tolist()
        self.bucket_intercepts = intercepts.tolist()
        self._trained = True
        return self

    def predict(self, coords: np.ndarray) -> np.ndarray:
        if not self.is_trained or self.router_coeffs is None:
            raise RuntimeError("HilbertRMI must be fitted before prediction")

        if self.lon_range is None or self.lat_range is None:
            raise RuntimeError("HilbertRMI missing coordinate ranges")

        hilbert_keys = compute_hilbert_keys(
            coords,
            num_bits=self.num_bits,
            lon_range=self.lon_range,
            lat_range=self.lat_range,
        )
        keys = hilbert_keys.astype(np.float64)
        stage1 = np.polyval(self.router_coeffs, keys)
        bucket_indices = np.clip(
            (stage1 * self.num_buckets).astype(int), 0, self.num_buckets - 1
        )

        slopes = np.asarray(self.bucket_slopes)
        intercepts = np.asarray(self.bucket_intercepts)
        preds = slopes[bucket_indices] * keys + intercepts[bucket_indices]
        return np.clip(preds, 0.0, 1.0)


class HilbertPGM(BaseLocationBaseline):
    """
    Piecewise linear approximation of the Hilbert-key CDF (PGM-Index style).
    """

    def __init__(
        self,
        epsilon: float = 1e-3,
        min_segment_size: int = 64,
        num_bits: int = 32,
        show_progress: bool = True,
    ):
        super().__init__()
        self.epsilon = float(epsilon)
        self.min_segment_size = int(min_segment_size)
        self.num_bits = int(num_bits)
        self.lon_range: Optional[Tuple[float, float]] = None
        self.lat_range: Optional[Tuple[float, float]] = None
        self.breakpoints: Optional[np.ndarray] = None
        self.slopes: Optional[np.ndarray] = None
        self.intercepts: Optional[np.ndarray] = None
        self.show_progress = bool(show_progress)

    def fit(self, coords: np.ndarray, ids: Sequence[str]) -> "HilbertPGM":
        self.lon_range, self.lat_range = compute_coordinate_ranges(coords)
        hilbert_keys = compute_hilbert_keys(
            coords,
            num_bits=self.num_bits,
            lon_range=self.lon_range,
            lat_range=self.lat_range,
        )

        cdf_targets = normalized_ranks(hilbert_keys)
        order = np.argsort(hilbert_keys)
        keys_sorted = hilbert_keys[order].astype(np.float64)
        positions_sorted = cdf_targets[order]

        unique_keys, unique_positions, counts = deduplicate_monotonic_series(keys_sorted, positions_sorted)
        keys = unique_keys.astype(np.float64)
        positions = unique_positions.astype(np.float64)
        weights = counts.astype(np.float64)

        total_points = len(keys)
        if total_points == 0:
            raise ValueError("HilbertPGM received empty key set after deduplication")

        # Prefix sums for fast weighted linear regression
        prefix_w = np.concatenate(([0.0], np.cumsum(weights)))
        prefix_wx = np.concatenate(([0.0], np.cumsum(weights * keys)))
        prefix_wy = np.concatenate(([0.0], np.cumsum(weights * positions)))
        prefix_wxx = np.concatenate(([0.0], np.cumsum(weights * keys * keys)))
        prefix_wxy = np.concatenate(([0.0], np.cumsum(weights * keys * positions)))

        def linear_fit_interval(start_idx: int, end_idx: int) -> Tuple[float, float]:
            """Compute weighted least squares line for keys[start:end+1]."""
            sum_w = prefix_w[end_idx + 1] - prefix_w[start_idx]
            if sum_w <= 1e-12:
                return 0.0, float(positions[start_idx : end_idx + 1].mean())

            sum_x = prefix_wx[end_idx + 1] - prefix_wx[start_idx]
            sum_y = prefix_wy[end_idx + 1] - prefix_wy[start_idx]
            sum_xx = prefix_wxx[end_idx + 1] - prefix_wxx[start_idx]
            sum_xy = prefix_wxy[end_idx + 1] - prefix_wxy[start_idx]

            denom = sum_w * sum_xx - sum_x * sum_x
            if abs(denom) <= 1e-12:
                return 0.0, float(sum_y / sum_w)

            slope = (sum_w * sum_xy - sum_x * sum_y) / denom
            intercept = (sum_y - slope * sum_x) / sum_w
            if not np.isfinite(slope) or not np.isfinite(intercept):
                return 0.0, float(sum_y / sum_w)
            return float(slope), float(intercept)

        segments: List[Tuple[float, float, float]] = []
        stack: List[Tuple[int, int]] = [(0, total_points - 1)]

        pbar = None
        progress_state = {"done": 0}
        log_state = {"next_threshold": None}

        if self.show_progress:
            if _TQDM_AVAILABLE and total_points > 0:
                pbar = tqdm(
                    total=total_points,
                    desc=f"HilbertPGM({self.num_bits}b)",
                    unit="pts",
                    leave=False,
                )
            elif total_points > 0:
                logging.info(
                    "HilbertPGM: tqdm is not installed; logging every 10%% progress step."
                )
                log_state["next_threshold"] = 0.1

        def finalize_segment(start_idx: int, end_idx: int, slope_val: float, intercept_val: float) -> None:
            segment_len = end_idx - start_idx + 1
            segments.append((keys[start_idx], slope_val, intercept_val))
            progress_state["done"] += segment_len

            if pbar is not None:
                pbar.update(segment_len)
            elif log_state["next_threshold"] is not None and total_points > 0:
                ratio = progress_state["done"] / total_points
                # Emit logs while surpassing threshold(s)
                while (
                    ratio + 1e-12 >= log_state["next_threshold"]
                    and log_state["next_threshold"] < 0.999
                ):
                    logging.info(
                        "HilbertPGM progress %.0f%% (%d/%d)",
                        min(ratio, 1.0) * 100.0,
                        progress_state["done"],
                        total_points,
                    )
                    log_state["next_threshold"] += 0.1

        while stack:
            start, end = stack.pop()
            if end - start + 1 <= self.min_segment_size:
                slope, intercept = linear_fit_interval(start, end)
                finalize_segment(start, end, slope, intercept)
                continue

            slope, intercept = linear_fit_interval(start, end)
            predicted = slope * keys[start : end + 1] + intercept
            error = np.abs(predicted - positions[start : end + 1])

            max_error = float(error.max())
            if max_error <= self.epsilon:
                finalize_segment(start, end, slope, intercept)
                continue

            split_rel = int(np.argmax(error))
            offset = max(self.min_segment_size // 2, split_rel)
            split_idx = min(end - 1, start + offset)
            stack.append((start, split_idx))
            stack.append((split_idx + 1, end))

        if pbar is not None:
            pbar.close()
        elif (
            log_state["next_threshold"] is not None
            and total_points > 0
            and progress_state["done"] < total_points
        ):
            logging.info(
                "HilbertPGM progress 100%% (%d/%d)",
                progress_state["done"],
                total_points,
            )

        segments.sort(key=lambda item: item[0])
        breakpoints = [seg[0] for seg in segments]
        slopes = [seg[1] for seg in segments]
        intercepts = [seg[2] for seg in segments]

        self.breakpoints = np.asarray(breakpoints, dtype=np.float64)
        self.slopes = np.asarray(slopes, dtype=np.float64)
        self.intercepts = np.asarray(intercepts, dtype=np.float64)
        self._trained = True
        return self

    def predict(self, coords: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("HilbertPGM must be fitted before prediction")
        assert self.breakpoints is not None and self.slopes is not None
        assert self.intercepts is not None

        if self.lon_range is None or self.lat_range is None:
            raise RuntimeError("HilbertPGM missing coordinate ranges")

        hilbert_keys = compute_hilbert_keys(
            coords,
            num_bits=self.num_bits,
            lon_range=self.lon_range,
            lat_range=self.lat_range,
        ).astype(np.float64)
        segment_ids = np.searchsorted(self.breakpoints, hilbert_keys, side="right") - 1
        segment_ids = np.clip(segment_ids, 0, len(self.slopes) - 1)

        slopes = self.slopes[segment_ids]
        intercepts = self.intercepts[segment_ids]
        preds = slopes * hilbert_keys + intercepts
        return np.clip(preds, 0.0, 1.0)


class HilbertGBDT(BaseLocationBaseline):
    """
    Gradient boosting baseline on Hilbert keys.
    """

    def __init__(self, num_bits: int = 32, **gbdt_kwargs):
        super().__init__()
        self.gbdt_kwargs = gbdt_kwargs
        self.num_bits = int(num_bits)
        self.lon_range: Optional[Tuple[float, float]] = None
        self.lat_range: Optional[Tuple[float, float]] = None
        self.model = None

    def fit(self, coords: np.ndarray, ids: Sequence[str]) -> "HilbertGBDT":
        try:
            from sklearn.ensemble import GradientBoostingRegressor
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "HilbertGBDT requires scikit-learn. "
                "Install via `pip install scikit-learn`."
            ) from exc

        self.lon_range, self.lat_range = compute_coordinate_ranges(coords)
        hilbert_keys = compute_hilbert_keys(
            coords,
            num_bits=self.num_bits,
            lon_range=self.lon_range,
            lat_range=self.lat_range,
        ).astype(np.float64)
        features = hilbert_keys.reshape(-1, 1)
        targets = normalized_ranks(hilbert_keys).astype(np.float64)

        model = GradientBoostingRegressor(**self.gbdt_kwargs)
        model.fit(features, targets)
        self.model = model
        self._trained = True
        return self

    def predict(self, coords: np.ndarray) -> np.ndarray:
        if not self.is_trained or self.model is None:
            raise RuntimeError("HilbertGBDT must be fitted before prediction")

        if self.lon_range is None or self.lat_range is None:
            raise RuntimeError("HilbertGBDT missing coordinate ranges")

        hilbert_keys = compute_hilbert_keys(
            coords,
            num_bits=self.num_bits,
            lon_range=self.lon_range,
            lat_range=self.lat_range,
        ).astype(np.float64)
        preds = self.model.predict(hilbert_keys.reshape(-1, 1))
        return np.clip(preds, 0.0, 1.0)


class BinaryAttentionBaseline(BaseLocationBaseline):
    """
    Wrapper around BinaryAttentionLearnedIndexModel for Hilbert-key CDF learning.
    """

    def __init__(
        self,
        num_bits: int = 32,
        d_model: int = 128,
        nhead: int = 4,
        num_encoder_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.0,
        epochs: int = 100,
        patience: int = 15,
        batch_size: int = 128,
        lr: float = 1e-3,
        device: Optional[str] = None,
        predict_batch_size: int = 16384,
        show_progress: bool = True,
    ):
        super().__init__()
        self.num_bits = int(num_bits)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_encoder_layers = int(num_encoder_layers)
        self.dim_feedforward = int(dim_feedforward)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self._train_device = resolve_torch_device(device)
        self._infer_device = torch.device("cpu")
        self.predict_batch_size = int(predict_batch_size)
        self.show_progress = bool(show_progress)

        self.model = BinaryAttentionLearnedIndexModel(
            num_bits=self.num_bits,
            d_model=self.d_model,
            nhead=self.nhead,
            num_encoder_layers=self.num_encoder_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
        )
        self.lon_range: Optional[Tuple[float, float]] = None
        self.lat_range: Optional[Tuple[float, float]] = None
        self.calibrator: Optional[AffineCalibrator] = None

    def fit(self, coords: np.ndarray, ids: Sequence[str]) -> "BinaryAttentionBaseline":
        self.lon_range, self.lat_range = compute_coordinate_ranges(coords)
        encoder = HilbertEncoder(
            num_bits=self.num_bits,
            lon_range=self.lon_range,
            lat_range=self.lat_range,
            validate_inputs=False,
        )
        hilbert_keys = encoder.encode_batch(coords)
        targets = normalized_ranks(hilbert_keys).astype(np.float32)
        bits = hilbert_keys_to_binary(hilbert_keys, self.num_bits)
        n = bits.shape[0]
        idx = np.arange(n)
        np.random.default_rng(42).shuffle(idx)
        n_val = max(1, int(n * 0.1))
        val_idx = idx[:n_val]
        train_idx = idx[n_val:]
        X_train = torch.from_numpy(bits[train_idx])
        y_train = torch.from_numpy(targets[train_idx].reshape(-1, 1))
        X_val = torch.from_numpy(bits[val_idx])
        y_val = torch.from_numpy(targets[val_idx].reshape(-1, 1))
        dl = DataLoader(TensorDataset(X_train, y_train), batch_size=self.batch_size, shuffle=True)
        self.model.to(self._train_device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = torch.nn.MSELoss()
        best_val = float("inf")
        best_state = None
        no_improve = 0
        for ep in range(self.epochs):
            self.model.train()
            it = dl if not _TQDM_AVAILABLE or not self.show_progress else tqdm(dl, desc=f"BinaryAttention {ep+1}/{self.epochs}", dynamic_ncols=True, leave=False)
            for xb, yb in it:
                xb = xb.to(self._train_device)
                yb = yb.to(self._train_device)
                opt.zero_grad()
                pred = self.model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                opt.step()
            self.model.eval()
            with torch.no_grad():
                val_dl = DataLoader(TensorDataset(X_val, y_val), batch_size=self.predict_batch_size, shuffle=False)
                preds = []
                for xvb, _ in val_dl:
                    pv = self.model(xvb.to(self._train_device)).cpu().numpy().ravel()
                    preds.append(pv)
                vp = np.clip(np.concatenate(preds, axis=0), 0.0, 1.0)
                vt = y_val.numpy().ravel()
                val_mse = float(np.mean((vp - vt) ** 2))
            if val_mse < best_val - 1e-6:
                best_val = val_mse
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    logging.info(
                        "BinaryAttention early stopping at epoch %d/%d (best val mse %.6f)",
                        ep + 1,
                        self.epochs,
                        best_val,
                    )
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        with torch.no_grad():
            val_dl = DataLoader(TensorDataset(X_val, y_val), batch_size=self.predict_batch_size, shuffle=False)
            preds = []
            for xvb, _ in val_dl:
                pv = self.model(xvb.to(self._train_device)).cpu().numpy().ravel()
                preds.append(pv)
            vp = np.clip(np.concatenate(preds, axis=0), 0.0, 1.0)
        self.calibrator = AffineCalibrator()
        self.calibrator.fit(vp, y_val.numpy().ravel())
        self.model.to(self._infer_device)
        self._trained = True
        return self

    def _encode_coords(self, coords: np.ndarray) -> np.ndarray:
        if self.lon_range is None or self.lat_range is None:
            raise RuntimeError("BinaryAttentionBaseline missing coordinate ranges")
        encoder = HilbertEncoder(
            num_bits=self.num_bits,
            lon_range=self.lon_range,
            lat_range=self.lat_range,
            validate_inputs=False,
        )
        return encoder.encode_batch(coords)

    def predict(self, coords: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("BinaryAttentionBaseline must be fitted before prediction")

        hilbert_keys = self._encode_coords(coords)
        outputs = np.zeros(len(coords), dtype=np.float64)

        self.model.eval()
        self.model.to(self._infer_device)

        batch_size = self.predict_batch_size
        for start in range(0, len(coords), batch_size):
            end = min(start + batch_size, len(coords))
            batch_keys = hilbert_keys[start:end]
            binary_inputs = hilbert_keys_to_binary(batch_keys, self.num_bits)
            batch_x = torch.from_numpy(binary_inputs).to(self._infer_device)
            with torch.no_grad():
                preds = self.model(batch_x).cpu().numpy().ravel()
            outputs[start:end] = preds
        outputs = np.clip(outputs, 0.0, 1.0)
        if self.calibrator is not None:
            return self.calibrator.transform(outputs)
        return outputs


class BinaryMLPBaseline(BaseLocationBaseline):
    """
    Baseline that replaces attention with a feed-forward MLP over binary Hilbert bits.
    """

    class _Model(torch.nn.Module):
        def __init__(self, num_bits: int, d_model: int, dropout: float):
            super().__init__()
            self.num_bits = num_bits
            self.d_model = d_model
            self.embedding = torch.nn.Embedding(2, d_model)
            self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=num_bits)
            self.output_head = torch.nn.Sequential(
                torch.nn.Linear(d_model * num_bits, 1024),
                torch.nn.ReLU(),
                torch.nn.Linear(1024, 256),
                torch.nn.ReLU(),
                torch.nn.Linear(256, 64),
                torch.nn.ReLU(),
                torch.nn.Linear(64, 1),
                torch.nn.Identity(),
            )
            for m in self.modules():
                if isinstance(m, torch.nn.Linear):
                    torch.nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        torch.nn.init.zeros_(m.bias)
                if isinstance(m, torch.nn.Embedding):
                    torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x.long()
            x = self.embedding(x) * math.sqrt(self.d_model)
            x = self.pos_encoder(x.permute(1, 0, 2)).permute(1, 0, 2)
            x = x.reshape(x.size(0), -1)
            return self.output_head(x)

    def __init__(
        self,
        num_bits: int = 32,
        d_model: int = 128,
        dropout: float = 0.0,
        epochs: int = 100,
        patience: int = 15,
        batch_size: int = 128,
        lr: float = 1e-3,
        device: Optional[str] = None,
        predict_batch_size: int = 16384,
        show_progress: bool = True,
    ):
        super().__init__()
        self.num_bits = int(num_bits)
        self.d_model = int(d_model)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self._train_device = resolve_torch_device(device)
        self._infer_device = torch.device("cpu")
        self.predict_batch_size = int(predict_batch_size)
        self.show_progress = bool(show_progress)

        self.model = self._Model(self.num_bits, self.d_model, self.dropout)
        self.lon_range: Optional[Tuple[float, float]] = None
        self.lat_range: Optional[Tuple[float, float]] = None
        self.calibrator: Optional[IsotonicCalibrator] = None

    def fit(self, coords: np.ndarray, ids: Sequence[str]) -> "BinaryMLPBaseline":
        self.lon_range, self.lat_range = compute_coordinate_ranges(coords)
        encoder = HilbertEncoder(
            num_bits=self.num_bits,
            lon_range=self.lon_range,
            lat_range=self.lat_range,
            validate_inputs=False,
        )
        hilbert_keys = encoder.encode_batch(coords)
        targets = normalized_ranks(hilbert_keys).astype(np.float32)
        bits = hilbert_keys_to_binary(hilbert_keys, self.num_bits)
        n = bits.shape[0]
        idx = np.arange(n)
        np.random.default_rng(42).shuffle(idx)
        n_val = max(1, int(n * 0.1))
        val_idx = idx[:n_val]
        train_idx = idx[n_val:]
        X_train = torch.from_numpy(bits[train_idx])
        y_train = torch.from_numpy(targets[train_idx].reshape(-1, 1))
        X_val = torch.from_numpy(bits[val_idx])
        y_val = torch.from_numpy(targets[val_idx].reshape(-1, 1))
        dl = DataLoader(TensorDataset(X_train, y_train), batch_size=self.batch_size, shuffle=True)
        self.model.to(self._train_device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = torch.nn.MSELoss()
        best_val = float("inf")
        best_state = None
        no_improve = 0
        for ep in range(self.epochs):
            self.model.train()
            it = dl if not _TQDM_AVAILABLE or not self.show_progress else tqdm(dl, desc=f"BinaryMLP {ep+1}/{self.epochs}", dynamic_ncols=True, leave=False)
            for xb, yb in it:
                xb = xb.to(self._train_device)
                yb = yb.to(self._train_device)
                opt.zero_grad()
                pred = self.model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                opt.step()
            self.model.eval()
            with torch.no_grad():
                val_dl = DataLoader(TensorDataset(X_val, y_val), batch_size=self.predict_batch_size, shuffle=False)
                preds = []
                for xvb, _ in val_dl:
                    pv = self.model(xvb.to(self._train_device)).cpu().numpy().ravel()
                    preds.append(pv)
                vp = np.clip(np.concatenate(preds, axis=0), 0.0, 1.0)
                vt = y_val.numpy().ravel()
                val_mse = float(np.mean((vp - vt) ** 2))
            if val_mse < best_val - 1e-6:
                best_val = val_mse
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    logging.info(
                        "BinaryMLP early stopping at epoch %d/%d (best val mse %.6f)",
                        ep + 1,
                        self.epochs,
                        best_val,
                    )
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        with torch.no_grad():
            val_dl = DataLoader(TensorDataset(X_val, y_val), batch_size=self.predict_batch_size, shuffle=False)
            preds = []
            for xvb, _ in val_dl:
                pv = self.model(xvb.to(self._train_device)).cpu().numpy().ravel()
                preds.append(pv)
            vp = np.clip(np.concatenate(preds, axis=0), 0.0, 1.0)
        self.calibrator = IsotonicCalibrator()
        self.calibrator.fit(vp, y_val.numpy().ravel())
        self.model.to(self._infer_device)
        self._trained = True
        return self

    def predict(self, coords: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("BinaryMLPBaseline must be fitted before prediction")

        if self.lon_range is None or self.lat_range is None:
            raise RuntimeError("BinaryMLPBaseline missing coordinate ranges")

        encoder = HilbertEncoder(
            num_bits=self.num_bits,
            lon_range=self.lon_range,
            lat_range=self.lat_range,
            validate_inputs=False,
        )
        hilbert_keys = encoder.encode_batch(coords)

        outputs = np.zeros(len(coords), dtype=np.float64)
        batch_size = self.predict_batch_size
        for start in range(0, len(coords), batch_size):
            end = min(start + batch_size, len(coords))
            batch_keys = hilbert_keys[start:end]
            binary_inputs = hilbert_keys_to_binary(batch_keys, self.num_bits)
            batch_x = torch.from_numpy(binary_inputs).to(self._infer_device)
            with torch.no_grad():
                preds = self.model(batch_x).cpu().numpy().ravel()
            outputs[start:end] = preds
        outputs = np.clip(outputs, 0.0, 1.0)
        if self.calibrator is not None:
            return self.calibrator.transform(outputs)
        return outputs

class BinaryBitMLPBaseline(BaseLocationBaseline):
    class _Model(torch.nn.Module):
        def __init__(self, num_bits: int, hidden_dims: Sequence[int], dropout: float):
            super().__init__()
            dims = [int(num_bits)] + [int(d) for d in hidden_dims]
            layers: List[torch.nn.Module] = []
            for i in range(len(dims) - 1):
                layers.append(torch.nn.Linear(dims[i], dims[i + 1]))
                layers.append(torch.nn.ReLU())
                if dropout > 0.0:
                    layers.append(torch.nn.Dropout(dropout))
            layers.append(torch.nn.Linear(dims[-1], 1))
            layers.append(torch.nn.Identity())
            self.net = torch.nn.Sequential(*layers)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x.float()
            return self.net(x)
    def __init__(
        self,
        num_bits: int = 32,
        hidden_dims: Sequence[int] = (64, 64),
        dropout: float = 0.0,
        epochs: int = 100,
        patience: int = 15,
        batch_size: int = 128,
        lr: float = 1e-3,
        device: Optional[str] = None,
        predict_batch_size: int = 16384,
        show_progress: bool = True,
    ):
        super().__init__()
        self.num_bits = int(num_bits)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self._train_device = resolve_torch_device(device)
        self._infer_device = torch.device("cpu")
        self.predict_batch_size = int(predict_batch_size)
        self.show_progress = bool(show_progress)
        self.model = self._Model(self.num_bits, self.hidden_dims, self.dropout)
        self.lon_range: Optional[Tuple[float, float]] = None
        self.lat_range: Optional[Tuple[float, float]] = None
        self.calibrator: Optional[IsotonicCalibrator] = None
    def fit(self, coords: np.ndarray, ids: Sequence[str]) -> "BinaryBitMLPBaseline":
        self.lon_range, self.lat_range = compute_coordinate_ranges(coords)
        encoder = HilbertEncoder(num_bits=self.num_bits, lon_range=self.lon_range, lat_range=self.lat_range, validate_inputs=False)
        hilbert_keys = encoder.encode_batch(coords)
        targets = normalized_ranks(hilbert_keys).astype(np.float32)
        bits = hilbert_keys_to_binary(hilbert_keys, self.num_bits).astype(np.float32)
        n = bits.shape[0]
        idx = np.arange(n)
        np.random.default_rng(42).shuffle(idx)
        n_val = max(1, int(n * 0.1))
        val_idx = idx[:n_val]
        train_idx = idx[n_val:]
        X_train = torch.from_numpy(bits[train_idx])
        y_train = torch.from_numpy(targets[train_idx].reshape(-1, 1))
        X_val = torch.from_numpy(bits[val_idx])
        y_val = torch.from_numpy(targets[val_idx].reshape(-1, 1))
        dl = DataLoader(TensorDataset(X_train, y_train), batch_size=self.batch_size, shuffle=True)
        self.model.to(self._train_device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = torch.nn.MSELoss()
        best_val = float("inf")
        best_state = None
        no_improve = 0
        for ep in range(self.epochs):
            self.model.train()
            it = dl if not _TQDM_AVAILABLE or not self.show_progress else tqdm(dl, desc=f"BinaryBitMLP {ep+1}/{self.epochs}", dynamic_ncols=True, leave=False)
            for xb, yb in it:
                xb = xb.to(self._train_device)
                yb = yb.to(self._train_device)
                opt.zero_grad()
                pred = self.model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                opt.step()
            self.model.eval()
            with torch.no_grad():
                val_dl = DataLoader(TensorDataset(X_val, y_val), batch_size=self.predict_batch_size, shuffle=False)
                preds = []
                for xvb, _ in val_dl:
                    pv = self.model(xvb.to(self._train_device)).cpu().numpy().ravel()
                    preds.append(pv)
                vp = np.clip(np.concatenate(preds, axis=0), 0.0, 1.0)
                vt = y_val.numpy().ravel()
                val_mse = float(np.mean((vp - vt) ** 2))
            if val_mse < best_val - 1e-6:
                best_val = val_mse
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        with torch.no_grad():
            val_dl = DataLoader(TensorDataset(X_val, y_val), batch_size=self.predict_batch_size, shuffle=False)
            preds = []
            for xvb, _ in val_dl:
                pv = self.model(xvb.to(self._train_device)).cpu().numpy().ravel()
                preds.append(pv)
            vp = np.clip(np.concatenate(preds, axis=0), 0.0, 1.0)
        self.calibrator = IsotonicCalibrator()
        self.calibrator.fit(vp, y_val.numpy().ravel())
        self.model.to(self._infer_device)
        self._trained = True
        return self
    def predict(self, coords: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("BinaryBitMLPBaseline must be fitted before prediction")
        if self.lon_range is None or self.lat_range is None:
            raise RuntimeError("BinaryBitMLPBaseline missing coordinate ranges")
        encoder = HilbertEncoder(num_bits=self.num_bits, lon_range=self.lon_range, lat_range=self.lat_range, validate_inputs=False)
        hilbert_keys = encoder.encode_batch(coords)
        bits = hilbert_keys_to_binary(hilbert_keys, self.num_bits).astype(np.float32)
        outputs = np.zeros(len(coords), dtype=np.float64)
        self.model.eval()
        self.model.to(self._infer_device)
        batch_size = self.predict_batch_size
        for start in range(0, len(coords), batch_size):
            end = min(start + batch_size, len(coords))
            x = torch.from_numpy(bits[start:end]).to(self._infer_device)
            with torch.no_grad():
                preds = self.model(x).cpu().numpy().ravel()
            outputs[start:end] = preds
        outputs = np.clip(outputs, 0.0, 1.0)
        if self.calibrator is not None:
            return self.calibrator.transform(outputs)
        return outputs

class BinaryBitAttentionBaseline(BinaryAttentionBaseline):
    def __init__(
        self,
        num_bits: int = 32,
        d_model: int = 64,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        epochs: int = 100,
        patience: int = 15,
        batch_size: int = 128,
        lr: float = 1e-3,
        device: Optional[str] = None,
        predict_batch_size: int = 16384,
        show_progress: bool = True,
    ):
        super().__init__(
            num_bits=num_bits,
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            epochs=epochs,
            patience=patience,
            batch_size=batch_size,
            lr=lr,
            device=device,
            predict_batch_size=predict_batch_size,
            show_progress=show_progress,
        )


class HilbertMLPBaseline(BaseLocationBaseline):
    """
    Baseline that feeds normalized Hilbert keys directly into an MLP.
    """

    def __init__(
        self,
        num_bits: int = 32,
        hidden_dim: int = 128,
        dropout: float = 0.0,
        epochs: int = 100,
        patience: int = 15,
        batch_size: int = 128,
        lr: float = 1e-3,
        device: Optional[str] = None,
        predict_batch_size: int = 16384,
        show_progress: bool = True,
    ):
        super().__init__()
        self.num_bits = int(num_bits)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.dropout = float(dropout)
        self.hidden_dim = int(hidden_dim)
        self._train_device = resolve_torch_device(device)
        self._infer_device = torch.device("cpu")
        self.predict_batch_size = int(predict_batch_size)
        self.show_progress = bool(show_progress)
        self.patience = int(patience)

        self.model = torch.nn.Sequential(
            torch.nn.Linear(1, self.hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Identity(),
            torch.nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(self.hidden_dim // 2, 1),
            torch.nn.Sigmoid(),
        )
        self.lon_range: Optional[Tuple[float, float]] = None
        self.lat_range: Optional[Tuple[float, float]] = None
        self.max_key = float((1 << self.num_bits) - 1)

    def fit(self, coords: np.ndarray, ids: Sequence[str]) -> "HilbertMLPBaseline":
        self.lon_range, self.lat_range = compute_coordinate_ranges(coords)
        encoder = HilbertEncoder(
            num_bits=self.num_bits,
            lon_range=self.lon_range,
            lat_range=self.lat_range,
            validate_inputs=False,
        )
        hilbert_keys = encoder.encode_batch(coords)
        targets = normalized_ranks(hilbert_keys).astype(np.float32)

        normalized_keys = (hilbert_keys.astype(np.float64) / self.max_key).astype(np.float32)

        features = torch.from_numpy(normalized_keys.reshape(-1, 1))
        labels = torch.from_numpy(targets.reshape(-1, 1))

        dataset = TensorDataset(features, labels)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)

        self.model.to(self._train_device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = torch.nn.MSELoss()

        train_with_progress(
            self.model,
            dataloader,
            self.epochs,
            self._train_device,
            optimizer,
            criterion,
            self.show_progress,
            "HilbertMLP",
            patience=self.patience,
        )

        self.model.eval()
        self.model.to(self._infer_device)
        self._trained = True
        return self

    def predict(self, coords: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("HilbertMLPBaseline must be fitted before prediction")

        if self.lon_range is None or self.lat_range is None:
            raise RuntimeError("HilbertMLPBaseline missing coordinate ranges")

        encoder = HilbertEncoder(
            num_bits=self.num_bits,
            lon_range=self.lon_range,
            lat_range=self.lat_range,
            validate_inputs=False,
        )
        hilbert_keys = encoder.encode_batch(coords)
        normalized_keys = (hilbert_keys.astype(np.float64) / self.max_key).astype(np.float32)

        outputs = np.zeros(len(coords), dtype=np.float64)
        batch_size = self.predict_batch_size
        for start in range(0, len(coords), batch_size):
            end = min(start + batch_size, len(coords))
            batch_features = torch.from_numpy(normalized_keys[start:end].reshape(-1, 1)).to(self._infer_device)
            with torch.no_grad():
                preds = self.model(batch_features).cpu().numpy().ravel()
            outputs[start:end] = preds

        return np.clip(outputs, 0.0, 1.0)


class BinaryConvBaseline(BaseLocationBaseline):
    """Convolutional baseline over binary Hilbert bit sequences."""

    class _Model(torch.nn.Module):
        def __init__(self, num_bits: int, d_model: int, conv_channels: int, dropout: float, kernel_size: int):
            super().__init__()
            self.num_bits = num_bits
            self.d_model = d_model
            padding = kernel_size // 2
            self.embedding = torch.nn.Embedding(2, d_model)
            self.conv_layers = torch.nn.Sequential(
                torch.nn.Conv1d(d_model, conv_channels, kernel_size, padding=padding),
                torch.nn.ReLU(),
                torch.nn.Conv1d(conv_channels, conv_channels, kernel_size, padding=padding),
                torch.nn.ReLU(),
                torch.nn.Conv1d(conv_channels, conv_channels, kernel_size, padding=padding),
                torch.nn.ReLU(),
                torch.nn.Conv1d(conv_channels, conv_channels, kernel_size, padding=padding),
                torch.nn.ReLU(),
            )
            self.pool = torch.nn.AdaptiveAvgPool1d(1)
            self.head = torch.nn.Sequential(
                torch.nn.Flatten(),
                torch.nn.Linear(conv_channels, 256),
                torch.nn.ReLU(),
                torch.nn.Linear(256, 64),
                torch.nn.ReLU(),
                torch.nn.Linear(64, 1),
                torch.nn.Sigmoid(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x.long()
            x = self.embedding(x)  # (batch, seq, d_model)
            x = x.permute(0, 2, 1)  # (batch, d_model, seq)
            x = self.conv_layers(x)
            x = self.pool(x).squeeze(-1)
            return self.head(x)

    def __init__(
        self,
        num_bits: int = 32,
        d_model: int = 64,
        conv_channels: int = 256,
        kernel_size: int = 5,
        dropout: float = 0.0,
        epochs: int = 100,
        patience: int = 15,
        batch_size: int = 128,
        lr: float = 1e-3,
        device: Optional[str] = None,
        predict_batch_size: int = 16384,
        show_progress: bool = True,
    ):
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be positive odd integer")

        self.num_bits = int(num_bits)
        self.d_model = int(d_model)
        self.conv_channels = int(conv_channels)
        self.kernel_size = int(kernel_size)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self._train_device = resolve_torch_device(device)
        self._infer_device = torch.device("cpu")
        self.predict_batch_size = int(predict_batch_size)
        self.show_progress = bool(show_progress)

        self.model = self._Model(self.num_bits, self.d_model, self.conv_channels, self.dropout, self.kernel_size)
        self.lon_range: Optional[Tuple[float, float]] = None
        self.lat_range: Optional[Tuple[float, float]] = None
        self.calibrator: Optional[AffineCalibrator] = None

    def fit(self, coords: np.ndarray, ids: Sequence[str]) -> "BinaryConvBaseline":
        self.lon_range, self.lat_range = compute_coordinate_ranges(coords)
        encoder = HilbertEncoder(
            num_bits=self.num_bits,
            lon_range=self.lon_range,
            lat_range=self.lat_range,
            validate_inputs=False,
        )
        hilbert_keys = encoder.encode_batch(coords)
        targets = normalized_ranks(hilbert_keys).astype(np.float32)
        bits = hilbert_keys_to_binary(hilbert_keys, self.num_bits)
        n = bits.shape[0]
        idx = np.arange(n)
        np.random.default_rng(42).shuffle(idx)
        n_val = max(1, int(n * 0.1))
        val_idx = idx[:n_val]
        train_idx = idx[n_val:]
        X_train = torch.from_numpy(bits[train_idx])
        y_train = torch.from_numpy(targets[train_idx].reshape(-1, 1))
        X_val = torch.from_numpy(bits[val_idx])
        y_val = torch.from_numpy(targets[val_idx].reshape(-1, 1))
        dl = DataLoader(TensorDataset(X_train, y_train), batch_size=self.batch_size, shuffle=True)
        self.model.to(self._train_device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = torch.nn.MSELoss()
        best_val = float("inf")
        best_state = None
        no_improve = 0
        for ep in range(self.epochs):
            self.model.train()
            it = dl if not _TQDM_AVAILABLE or not self.show_progress else tqdm(dl, desc=f"BinaryConv {ep+1}/{self.epochs}", dynamic_ncols=True, leave=False)
            for xb, yb in it:
                xb = xb.to(self._train_device)
                yb = yb.to(self._train_device)
                opt.zero_grad()
                pred = self.model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                opt.step()
            self.model.eval()
            with torch.no_grad():
                val_dl = DataLoader(TensorDataset(X_val, y_val), batch_size=self.predict_batch_size, shuffle=False)
                preds = []
                for xvb, _ in val_dl:
                    pv = self.model(xvb.to(self._train_device)).cpu().numpy().ravel()
                    preds.append(pv)
                vp = np.clip(np.concatenate(preds, axis=0), 0.0, 1.0)
                vt = y_val.numpy().ravel()
                val_mse = float(np.mean((vp - vt) ** 2))
            if val_mse < best_val - 1e-6:
                best_val = val_mse
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        with torch.no_grad():
            val_dl = DataLoader(TensorDataset(X_val, y_val), batch_size=self.predict_batch_size, shuffle=False)
            preds = []
            for xvb, _ in val_dl:
                pv = self.model(xvb.to(self._train_device)).cpu().numpy().ravel()
                preds.append(pv)
            vp = np.clip(np.concatenate(preds, axis=0), 0.0, 1.0)
        self.calibrator = AffineCalibrator()
        self.calibrator.fit(np.clip(vp, 0.0, 1.0), y_val.numpy().ravel())
        self.model.to(self._infer_device)
        self._trained = True
        return self

    def predict(self, coords: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("BinaryConvBaseline must be fitted before prediction")

        if self.lon_range is None or self.lat_range is None:
            raise RuntimeError("BinaryConvBaseline missing coordinate ranges")

        encoder = HilbertEncoder(
            num_bits=self.num_bits,
            lon_range=self.lon_range,
            lat_range=self.lat_range,
            validate_inputs=False,
        )
        hilbert_keys = encoder.encode_batch(coords)

        outputs = np.zeros(len(coords), dtype=np.float64)
        batch_size = self.predict_batch_size
        for start in range(0, len(coords), batch_size):
            end = min(start + batch_size, len(coords))
            batch_keys = hilbert_keys[start:end]
            binary_inputs = hilbert_keys_to_binary(batch_keys, self.num_bits)
            batch_x = torch.from_numpy(binary_inputs).to(self._infer_device)
            with torch.no_grad():
                preds = self.model(batch_x).cpu().numpy().ravel()
            outputs[start:end] = preds
        outputs = np.clip(outputs, 0.0, 1.0)
        if self.calibrator is not None:
            return self.calibrator.transform(outputs)
        return outputs

# ---------------------------------------------------------------------------
# Alternative dimensionality reduction baselines
# ---------------------------------------------------------------------------


class LISAIndexer(BaseLocationBaseline):
    def __init__(self, n_parts_each_dim: int = 128, n_piecewise_models: int = 512, sigma: int = 64, eta: float = 1.0):
        super().__init__()
        self.n_parts_each_dim = int(n_parts_each_dim)
        self.n_piecewise_models = int(n_piecewise_models)
        self.sigma = int(sigma)
        self.eta = float(eta)
        self.x_split_points: Optional[np.ndarray] = None
        self.x_front_points: Optional[np.ndarray] = None
        self.x_cell_lens: Optional[np.ndarray] = None
        self.y_min: float = 0.0
        self.y_max: float = 1.0
        self.model_split_mappings: Optional[np.ndarray] = None
        self.model_split_mappings_without_tail: Optional[np.ndarray] = None
        self.col_min_mappings: Optional[np.ndarray] = None
        self.alphas_list: Optional[List[np.ndarray]] = None
        self.betas_list: Optional[List[np.ndarray]] = None
        self.col_offsets: Optional[np.ndarray] = None
        self.col_sizes: Optional[np.ndarray] = None
        self.alphas_matrix: Optional[np.ndarray] = None
        self.betas_matrix: Optional[np.ndarray] = None
        self.total_count: int = 0

    def _prepare_splits(self, x: np.ndarray) -> None:
        qs = np.linspace(0.0, 1.0, self.n_parts_each_dim + 1)
        ub = np.quantile(x, qs)
        fp = np.zeros_like(ub)
        fp[1:] = ub[:-1]
        cl = ub - fp
        self.x_split_points = ub
        self.x_front_points = fp
        self.x_cell_lens = cl

    def _monotone_mapping(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        sp = self.x_split_points
        fp = self.x_front_points
        cl = self.x_cell_lens
        idx = np.searchsorted(sp[:-1], x, side="right")
        idx = np.clip(idx, 0, self.n_parts_each_dim - 1)
        ratio = (x - fp[idx]) / np.maximum(cl[idx], 1e-12)
        y_norm = (y - self.y_min) / max(self.y_max - self.y_min, 1e-12)
        return ratio * self.eta + y_norm * (self.n_parts_each_dim - 1) + idx * self.n_parts_each_dim

    def _train_piecewise(self, mappings_sorted: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = mappings_sorted.shape[0]
        if n == 0:
            return np.zeros((self.sigma,), dtype=np.float64), np.zeros((self.sigma,), dtype=np.float64)
        step = max(1, n // self.sigma)
        split_idx = np.arange(0, self.sigma) * step
        split_idx = np.clip(split_idx, 0, n - 1)
        betas = mappings_sorted[split_idx].reshape(-1)
        A = np.maximum(mappings_sorted.reshape(-1, 1) - betas.reshape(1, -1), 0.0)
        y = np.arange(n, dtype=np.float64)
        ATA = A.T @ A
        ATy = A.T @ y
        try:
            alphas = np.linalg.solve(ATA + np.eye(self.sigma) * 1e-8, ATy)
        except Exception:
            alphas = np.linalg.lstsq(A, y, rcond=None)[0]
        return alphas.astype(np.float64), betas.astype(np.float64)

    def fit(self, coords: np.ndarray, ids: Sequence[str]) -> "LISAIndexer":
        x = coords[:, 0].astype(np.float64)
        y = coords[:, 1].astype(np.float64)
        self._prepare_splits(x)
        self.y_min = float(y.min())
        self.y_max = float(y.max())
        mappings = self._monotone_mapping(x, y)
        order = np.argsort(mappings, kind="mergesort")
        mappings_sorted = mappings[order]
        n = mappings_sorted.shape[0]
        self.total_count = int(n)
        boundaries = np.linspace(0, n, self.n_piecewise_models + 1, dtype=np.int64)
        self.model_split_mappings = np.zeros(self.n_piecewise_models, dtype=np.float64)
        self.col_min_mappings = np.zeros(self.n_piecewise_models, dtype=np.float64)
        self.col_offsets = np.zeros(self.n_piecewise_models, dtype=np.int64)
        self.alphas_list = []
        self.betas_list = []
        offset = 0
        sizes = []
        for i in range(self.n_piecewise_models):
            b = boundaries[i]
            e = boundaries[i + 1]
            seg = mappings_sorted[b:e]
            if seg.size == 0:
                self.alphas_list.append(np.zeros((self.sigma,), dtype=np.float64))
                self.betas_list.append(np.zeros((self.sigma,), dtype=np.float64))
                self.col_min_mappings[i] = 0.0
                self.col_offsets[i] = offset
                sizes.append(0)
                continue
            self.col_min_mappings[i] = float(seg[0])
            self.col_offsets[i] = offset
            alphas, betas = self._train_piecewise(seg - seg[0])
            self.alphas_list.append(alphas)
            self.betas_list.append(betas)
            offset += seg.size
            sizes.append(seg.size)
        if n > 0:
            for i in range(self.n_piecewise_models - 1):
                boundary_idx = min(boundaries[i + 1], n - 1)
                self.model_split_mappings[i] = float(mappings_sorted[boundary_idx])
            self.model_split_mappings[-1] = float(np.nextafter(mappings_sorted[-1], np.inf))
        else:
            self.model_split_mappings.fill(0.0)
        self.model_split_mappings_without_tail = self.model_split_mappings[:-1]
        self.col_sizes = np.array(sizes, dtype=np.int64)
        self.alphas_matrix = np.stack(self.alphas_list, axis=0) if self.alphas_list else np.zeros((0, self.sigma), dtype=np.float64)
        self.betas_matrix = np.stack(self.betas_list, axis=0) if self.betas_list else np.zeros((0, self.sigma), dtype=np.float64)
        self._trained = True
        return self

    def predict(self, coords: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("LISAIndexer must be fitted before prediction")
        x = coords[:, 0].astype(np.float64)
        y = coords[:, 1].astype(np.float64)
        m = self._monotone_mapping(x, y)
        splits = self.model_split_mappings_without_tail
        col_idxes = np.searchsorted(splits, m, side="right")
        col_idxes = np.clip(col_idxes, 0, self.n_piecewise_models - 1)
        base = self.col_min_mappings[col_idxes]
        trans = np.maximum(m - base, 0.0)
        betas = self.betas_matrix[col_idxes]
        alphas = self.alphas_matrix[col_idxes]
        z = np.maximum(trans[:, None] - betas, 0.0)
        local = np.sum(z * alphas, axis=1)
        max_local = np.maximum(self.col_sizes[col_idxes] - 1, 0).astype(np.float64)
        local = np.clip(local, 0.0, max_local)
        preds = self.col_offsets[col_idxes].astype(np.float64) + local
        if self.total_count <= 0:
            return np.zeros_like(preds)
        return np.clip(preds / float(self.total_count), 0.0, 1.0)


class PCACDFIndexer(BaseLocationBaseline):
    """
    PCA projection followed by empirical CDF.
    """

    def __init__(self, whiten: bool = False):
        super().__init__()
        self.whiten = bool(whiten)
        self.pca = None
        self.values: Optional[np.ndarray] = None
        self.quantiles: Optional[np.ndarray] = None

    def fit(self, coords: np.ndarray, ids: Sequence[str]) -> "PCACDFIndexer":
        try:
            from sklearn.decomposition import PCA
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "PCACDFIndexer requires scikit-learn. "
                "Install via `pip install scikit-learn`."
            ) from exc

        coords_np = coords.astype(np.float64)
        self.pca = PCA(n_components=1, whiten=self.whiten, random_state=42)
        projected = self.pca.fit_transform(coords_np).ravel()

        self.values, self.quantiles = empirical_cdf(projected)
        self._trained = True
        return self

    def predict(self, coords: np.ndarray) -> np.ndarray:
        if not self.is_trained or self.pca is None:
            raise RuntimeError("PCACDFIndexer must be fitted before prediction")
        assert self.values is not None and self.quantiles is not None

        projected = self.pca.transform(coords.astype(np.float64)).ravel()
        preds = interpolate_cdf(self.values, self.quantiles, projected)
        return np.clip(preds, 0.0, 1.0)


class UMAPCDFIndexer(BaseLocationBaseline):
    """
    UMAP projection followed by empirical CDF.
    """

    def __init__(self, n_neighbors: int = 15, min_dist: float = 0.1, random_state: int = 42):
        super().__init__()
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.random_state = random_state
        self.reducer = None
        self.values: Optional[np.ndarray] = None
        self.quantiles: Optional[np.ndarray] = None

    def fit(self, coords: np.ndarray, ids: Sequence[str]) -> "UMAPCDFIndexer":
        try:
            import umap  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "UMAPCDFIndexer requires umap-learn. "
                "Install via `pip install umap-learn`."
            ) from exc

        reducer = umap.UMAP(
            n_components=1,
            n_neighbors=self.n_neighbors,
            min_dist=self.min_dist,
            random_state=self.random_state,
        )
        projected = reducer.fit_transform(coords.astype(np.float64)).ravel()

        self.reducer = reducer
        self.values, self.quantiles = empirical_cdf(projected)
        self._trained = True
        return self

    def predict(self, coords: np.ndarray) -> np.ndarray:
        if not self.is_trained or self.reducer is None:
            raise RuntimeError("UMAPCDFIndexer must be fitted before prediction")
        assert self.values is not None and self.quantiles is not None

        projected = self.reducer.transform(coords.astype(np.float64)).ravel()
        preds = interpolate_cdf(self.values, self.quantiles, projected)
        return np.clip(preds, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 2D learned structures
# ---------------------------------------------------------------------------


class LearnedKDTree(BaseLocationBaseline):
    """
    Axis-aligned KD-Tree with learned split-axis selection via logistic models.
    """

    @dataclass
    class Node:
        axis: Optional[int] = None
        threshold: Optional[float] = None
        left: Optional["LearnedKDTree.Node"] = None
        right: Optional["LearnedKDTree.Node"] = None
        indices: Optional[np.ndarray] = None

    def __init__(self, leaf_size: int = 128, max_depth: int = 20, training_steps: int = 30):
        super().__init__()
        self.leaf_size = int(leaf_size)
        self.max_depth = int(max_depth)
        self.training_steps = int(training_steps)
        self.root: Optional[LearnedKDTree.Node] = None
        self.coords: Optional[np.ndarray] = None
        self.ids: Optional[List[str]] = None

    def _train_logistic_split(
        self,
        values: np.ndarray,
        labels: np.ndarray,
    ) -> Tuple[float, float, float]:
        device = torch.device("cpu")
        x = torch.from_numpy(values.reshape(-1, 1)).float().to(device)
        y = torch.from_numpy(labels.reshape(-1, 1)).float().to(device)

        model = torch.nn.Linear(1, 1)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

        for _ in range(self.training_steps):
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            logits = model(x)
            final_loss = float(loss_fn(logits, y).cpu().item())
            weight = float(model.weight.cpu().item())
            bias = float(model.bias.cpu().item())

        if abs(weight) < 1e-6:
            threshold = float(np.median(values))
        else:
            threshold = -bias / weight

        return final_loss, weight, threshold

    def _build_node(
        self,
        indices: np.ndarray,
        depth: int,
    ) -> "LearnedKDTree.Node":
        node = LearnedKDTree.Node()

        if depth >= self.max_depth or len(indices) <= self.leaf_size:
            node.indices = indices
            return node

        coords = self.coords[indices]
        axis_losses: List[Tuple[float, int, float]] = []

        for axis in (0, 1):
            axis_values = coords[:, axis]
            median = np.median(axis_values)
            labels = (axis_values <= median).astype(np.float32)
            loss, weight, threshold = self._train_logistic_split(axis_values, labels)
            axis_losses.append((loss, axis, threshold))

        axis_losses.sort(key=lambda item: item[0])
        best_loss, best_axis, best_threshold = axis_losses[0]

        left_mask = coords[:, best_axis] <= best_threshold
        right_mask = ~left_mask

        if not left_mask.any() or not right_mask.any():
            node.indices = indices
            return node

        node.axis = best_axis
        node.threshold = float(best_threshold)
        node.left = self._build_node(indices[left_mask], depth + 1)
        node.right = self._build_node(indices[right_mask], depth + 1)
        return node

    def fit(self, coords: np.ndarray, ids: Sequence[str]) -> "LearnedKDTree":
        self.coords = coords.astype(np.float64)
        self.ids = list(ids)
        all_indices = np.arange(len(coords))
        self.root = self._build_node(all_indices, depth=0)
        self._trained = True
        return self

    def _traverse(self, coord: np.ndarray, node: "LearnedKDTree.Node") -> List[int]:
        if node.indices is not None:
            return node.indices.tolist()

        assert node.axis is not None and node.threshold is not None
        if coord[node.axis] <= node.threshold:
            return self._traverse(coord, node.left)
        return self._traverse(coord, node.right)

    def predict(self, coords: np.ndarray) -> np.ndarray:
        if not self.is_trained or self.root is None:
            raise RuntimeError("LearnedKDTree must be fitted before prediction")

        leaf_ids: List[int] = []
        for coord in coords.astype(np.float64):
            indices = self._traverse(coord, self.root)
            leaf_ids.append(indices[0] if indices else -1)

        max_id = max(leaf_ids) if leaf_ids else 0
        if max_id <= 0:
            return np.zeros(len(coords), dtype=np.float64)

        return np.asarray(leaf_ids, dtype=np.float64) / float(max_id + 1)


class LearnedGrid(BaseLocationBaseline):
    """
    Density-aware learned grid that maps coordinates to discrete cell IDs.
    """

    def __init__(self, num_cells: int = 256, max_kmeans_iter: int = 50, training_steps: int = 30):
        super().__init__()
        if num_cells <= 1:
            raise ValueError("num_cells must be greater than 1")
        self.num_cells = int(num_cells)
        self.max_kmeans_iter = int(max_kmeans_iter)
        self.training_steps = int(training_steps)

        self.centroids: Optional[np.ndarray] = None
        self.model: Optional[torch.nn.Module] = None
        self._normalization: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def _normalize(self, coords: np.ndarray) -> np.ndarray:
        assert self._normalization is not None
        mean, std = self._normalization
        return (coords - mean) / std

    def _kmeans(self, coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed=42)
        indices = rng.choice(len(coords), size=self.num_cells, replace=False)
        centroids = coords[indices].copy()

        for _ in range(self.max_kmeans_iter):
            distances = np.linalg.norm(coords[:, None, :] - centroids[None, :, :], axis=2)
            assignments = distances.argmin(axis=1)

            new_centroids = np.array(
                [
                    coords[assignments == k].mean(axis=0) if np.any(assignments == k) else centroids[k]
                    for k in range(self.num_cells)
                ]
            )

            if np.allclose(new_centroids, centroids):
                break
            centroids = new_centroids

        return centroids, assignments

    def _train_classifier(self, features: np.ndarray, labels: np.ndarray) -> torch.nn.Module:
        device = torch.device("cpu")
        x = torch.from_numpy(features).float().to(device)
        y = torch.from_numpy(labels).long().to(device)

        model = torch.nn.Sequential(
            torch.nn.Linear(2, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, self.num_cells),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        loss_fn = torch.nn.CrossEntropyLoss()

        for _ in range(self.training_steps):
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

        return model

    def fit(self, coords: np.ndarray, ids: Sequence[str]) -> "LearnedGrid":
        coords_np = coords.astype(np.float64)
        mean = coords_np.mean(axis=0, keepdims=True)
        std = coords_np.std(axis=0, keepdims=True) + 1e-6
        self._normalization = (mean, std)

        normalized = self._normalize(coords_np)
        centroids, assignments = self._kmeans(normalized)
        self.centroids = centroids
        self.model = self._train_classifier(normalized, assignments)
        self._trained = True
        return self

    def predict(self, coords: np.ndarray) -> np.ndarray:
        if not self.is_trained or self.model is None:
            raise RuntimeError("LearnedGrid must be fitted before prediction")

        normalized = self._normalize(coords.astype(np.float64))
        with torch.no_grad():
            logits = self.model(torch.from_numpy(normalized).float())
            assignments = torch.argmax(logits, dim=1).cpu().numpy()

        return assignments.astype(np.float64) / float(self.num_cells)


class LearnedRTree(BaseLocationBaseline):
    """
    Simplified R-Tree with learned node splitting via logistic gating.
    """

    @dataclass
    class Entry:
        bbox: np.ndarray  # [min_x, min_y, max_x, max_y]
        index: int

    @dataclass
    class Node:
        entries: List["LearnedRTree.Entry"]
        children: List["LearnedRTree.Node"]
        bbox: np.ndarray
        is_leaf: bool
        logistic_weight: Optional[np.ndarray] = None
        logistic_bias: Optional[float] = None

    def __init__(self, max_entries: int = 64, training_steps: int = 30):
        super().__init__()
        self.max_entries = int(max_entries)
        self.training_steps = int(training_steps)
        self.root: Optional[LearnedRTree.Node] = None
        self.coords: Optional[np.ndarray] = None
        self.ids: Optional[List[str]] = None

    def _bbox_from_points(self, coords: np.ndarray) -> np.ndarray:
        min_vals = coords.min(axis=0)
        max_vals = coords.max(axis=0)
        return np.array([min_vals[0], min_vals[1], max_vals[0], max_vals[1]], dtype=np.float64)

    def _gated_split(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        device = torch.device("cpu")
        x = torch.from_numpy(points).float().to(device)
        # Initialize with random hyperplane
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-2)

        def compute_loss(logits: torch.Tensor) -> torch.Tensor:
            probs = torch.sigmoid(logits)
            left_weight = probs.squeeze()
            right_weight = 1.0 - left_weight

            left_mass = torch.clamp(left_weight.sum(), min=1.0)
            right_mass = torch.clamp(right_weight.sum(), min=1.0)

            left_centroid = (x * left_weight).sum(dim=0) / left_mass
            right_centroid = (x * right_weight).sum(dim=0) / right_mass

            left_extent = torch.abs(x - left_centroid) * left_weight.unsqueeze(1)
            right_extent = torch.abs(x - right_centroid) * right_weight.unsqueeze(1)

            left_area = left_extent.sum() / left_mass
            right_area = right_extent.sum() / right_mass
            balance = torch.abs(left_mass - right_mass) / (left_mass + right_mass)

            return left_area + right_area + 0.1 * balance

        for _ in range(self.training_steps):
            optimizer.zero_grad()
            logits = model(x)
            loss = compute_loss(logits)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            logits = model(x)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            mask = probs >= 0.5
            weight = model.weight.detach().cpu().numpy().ravel()
            bias = float(model.bias.detach().cpu().item())

        if not mask.any() or mask.all():
            mask = probs >= np.median(probs)

        return mask, probs, weight, bias

    def _split_node(self, node: "LearnedRTree.Node") -> None:
        points = np.array([entry.bbox[:2] for entry in node.entries])
        mask, _, weight, bias = self._gated_split(points)

        left_entries = [entry for entry, flag in zip(node.entries, mask) if flag]
        right_entries = [entry for entry, flag in zip(node.entries, ~mask) if flag]

        if not left_entries or not right_entries:
            mid = len(node.entries) // 2
            left_entries = node.entries[:mid]
            right_entries = node.entries[mid:]

        node.entries = []
        node.children = []
        node.is_leaf = False
        node.logistic_weight = weight
        node.logistic_bias = bias

        for subset in (left_entries, right_entries):
            bbox = self._bbox_from_points(np.array([entry.bbox[:2] for entry in subset]))
            child = LearnedRTree.Node(entries=subset, children=[], bbox=bbox, is_leaf=True)
            node.children.append(child)

    def fit(self, coords: np.ndarray, ids: Sequence[str]) -> "LearnedRTree":
        self.coords = coords.astype(np.float64)
        self.ids = list(ids)

        root_bbox = self._bbox_from_points(self.coords)
        entries = [
            LearnedRTree.Entry(
                bbox=np.array([coord[0], coord[1], coord[0], coord[1]], dtype=np.float64),
                index=i,
            )
            for i, coord in enumerate(self.coords)
        ]

        self.root = LearnedRTree.Node(entries=entries, children=[], bbox=root_bbox, is_leaf=True)

        nodes_to_process = [self.root]
        while nodes_to_process:
            node = nodes_to_process.pop()
            if len(node.entries) > self.max_entries:
                self._split_node(node)
                nodes_to_process.extend(node.children)

        self._trained = True
        return self

    def _predict_leaf(self, coord: np.ndarray, node: "LearnedRTree.Node") -> int:
        if node.is_leaf:
            if not node.entries:
                return -1
            return node.entries[0].index

        assert node.logistic_weight is not None and node.logistic_bias is not None
        logits = float(np.dot(node.logistic_weight, coord) + node.logistic_bias)
        prob = 1.0 / (1.0 + math.exp(-logits))
        child = node.children[0] if prob >= 0.5 else node.children[1]
        return self._predict_leaf(coord, child)

    def predict(self, coords: np.ndarray) -> np.ndarray:
        if not self.is_trained or self.root is None:
            raise RuntimeError("LearnedRTree must be fitted before prediction")

        leaf_ids = [self._predict_leaf(coord, self.root) for coord in coords.astype(np.float64)]
        max_id = max(leaf_ids) if leaf_ids else 0
        if max_id <= 0:
            return np.zeros(len(coords), dtype=np.float64)

        return np.asarray(leaf_ids, dtype=np.float64) / float(max_id + 1)


class PaperHBTrie(BaseLocationBaseline):
    """

    Paper-accurate Hierarchical Binary Trie (HB-Trie).

    Each Hilbert key is represented as a binary path ``b ∈ {0,1}^B``.
    At depth ``l`` an internal node inspects the ``l``-th group of ``P`` bits
    and routes by direct array lookup (single bitwise operation, no matrix
    multiplication).  When a partition satisfies a linearity criterion it
    becomes a leaf housing a two-parameter linear model::

        Offset ≈ α · Scalar(b) + β

    The learned approximation is confined to leaf nodes where the local key
    distribution is smooth; all global discontinuities (Hilbert fold boundaries)
    are resolved by exact bitwise routing in internal nodes.
    """

    class _Node:
        __slots__ = ("children", "is_leaf", "alpha", "beta",
                     "hilbert_keys", "indices", "depth", "bit_group")

        def __init__(self):
            self.children: Optional[list] = None
            self.is_leaf: bool = False
            self.alpha: float = 0.0
            self.beta: float = 0.0
            self.hilbert_keys: Optional[np.ndarray] = None
            self.indices: Optional[list] = None
            self.depth: int = 0
            self.bit_group: int = 0

    def __init__(
        self,
        num_bits: int = 32,
        bits_per_level: int = 4,
        min_leaf_size: int = 64,
        max_depth: int = 10,
    ):
        super().__init__()
        self.num_bits = int(num_bits)
        self.bits_per_level = int(bits_per_level)
        self.min_leaf_size = int(min_leaf_size)
        self.max_depth = int(max_depth)
        self.lon_range: Optional[Tuple[float, float]] = None
        self.lat_range: Optional[Tuple[float, float]] = None
        self._encoder: Optional[HilbertEncoder] = None
        self._max_key: int = (1 << num_bits) - 1
        self._root: Optional["PaperHBTrie._Node"] = None
        self._key_min: np.uint64 = np.uint64(0)
        self._key_max: np.uint64 = np.uint64(0)

    def fit(self, coords: np.ndarray, ids: Sequence[str]) -> "PaperHBTrie":
        self.lon_range, self.lat_range = compute_coordinate_ranges(coords)
        self._encoder = HilbertEncoder(
            num_bits=self.num_bits,
            lon_range=self.lon_range,
            lat_range=self.lat_range,
            validate_inputs=False,
        )
        hilbert_keys = self._encoder.encode_batch(coords).astype(np.uint64)
        self._key_min = hilbert_keys.min()
        self._key_max = hilbert_keys.max()
        order = np.argsort(hilbert_keys)
        sorted_keys = hilbert_keys[order]
        sorted_idx = order.tolist()

        self._root = self._Node()
        self._build(self._root, sorted_keys, sorted_idx, depth=0, bit_group=0)
        self._trained = True
        return self

    def _build(
        self,
        node: "_Node",
        keys: np.ndarray,
        indices: list,
        depth: int,
        bit_group: int,
    ) -> None:
        node.hilbert_keys = keys
        node.indices = indices
        node.depth = depth
        node.bit_group = bit_group

        n = len(keys)
        if n == 0:
            node.is_leaf = True
            return

        if depth >= self.max_depth or n <= self.min_leaf_size:
            node.is_leaf = True
            self._fit_leaf_model(node)
            return

        group_size = self.bits_per_level
        bit_offset = bit_group * group_size
        if bit_offset + group_size > self.num_bits:
            node.is_leaf = True
            self._fit_leaf_model(node)
            return

        mask = (1 << group_size) - 1
        shifted = (keys >> (self.num_bits - bit_offset - group_size)) & mask

        unique_vals = int(np.unique(shifted).size)

        if unique_vals <= 1 or n <= self.min_leaf_size:
            node.is_leaf = True
            self._fit_leaf_model(node)
            return

        max_children = 1 << group_size
        node.children = [None] * max_children
        for val in range(max_children):
            mask_local = shifted == val
            child_keys = keys[mask_local]
            child_idx = [indices[i] for i in range(len(indices)) if mask_local[i]]
            if len(child_keys) == 0:
                continue
            child_node = self._Node()
            self._build(
                child_node, child_keys, child_idx,
                depth=depth + 1, bit_group=bit_group + 1,
            )
            node.children[val] = child_node

    def _fit_leaf_model(self, node: "_Node") -> None:
        keys = node.hilbert_keys
        n = len(keys)
        if n < 2:
            self._set_leaf_identity(node)
            return
        key_range = max(int(self._key_max) - int(self._key_min), 1)
        keys_norm = (keys.astype(np.float64) - float(self._key_min)) / key_range
        ranks = np.arange(n, dtype=np.float64) / max(n - 1, 1)
        alpha, beta = self._linear_fit(keys_norm, ranks)
        node.alpha = alpha
        node.beta = beta
        node.is_leaf = True

    def _set_leaf_identity(self, node: "_Node") -> None:
        node.alpha = 1.0
        node.beta = 0.0
        node.is_leaf = True

    @staticmethod
    def _linear_fit(x: np.ndarray, y: np.ndarray):
        x_mean = x.mean()
        y_mean = y.mean()
        dx = x - x_mean
        dy = y - y_mean
        num = np.dot(dx, dy)
        den = np.dot(dx, dx)
        if den < 1e-12:
            return 0.0, y_mean
        alpha = num / den
        beta = y_mean - alpha * x_mean
        return alpha, beta

    def predict(self, coords: np.ndarray) -> np.ndarray:
        if not self._trained:
            raise RuntimeError("PaperHBTrie must be fitted before prediction")
        keys = self._encoder.encode_batch(coords).astype(np.uint64)
        preds = np.empty(len(keys), dtype=np.float64)
        for i, k in enumerate(keys):
            preds[i] = self._predict_key(k)
        return np.clip(preds, 0.0, 1.0)

    def _predict_key(self, key: np.uint64) -> float:
        node = self._root
        depth = 0
        bit_group = 0
        while not node.is_leaf and node.children is not None:
            if depth >= self.max_depth:
                break
            group_size = self.bits_per_level
            bit_offset = bit_group * group_size
            if bit_offset + group_size > self.num_bits:
                break
            mask = (1 << group_size) - 1
            val = (int(key) >> (self.num_bits - bit_offset - group_size)) & mask
            child = node.children[val] if val < len(node.children) else None
            if child is None:
                break
            node = child
            depth += 1
            bit_group += 1
        key_range = max(int(self._key_max) - int(self._key_min), 1)
        scalar = (float(key) - float(self._key_min)) / key_range
        return float(node.alpha) * scalar + float(node.beta)

    def get_model_size_bytes(self) -> int:
        return self._node_size(self._root)

    def _node_size(self, node: Optional["_Node"]) -> int:
        if node is None:
            return 0
        size = 72
        if node.children is not None:
            size += len(node.children) * 8
            for c in node.children:
                size += self._node_size(c)
        return size


# ---------------------------------------------------------------------------
# Baseline factory
# ---------------------------------------------------------------------------


BASELINE_REGISTRY = {
    "hilbert_rmi": HilbertRMI,
    "hilbert_pgm": HilbertPGM,
    "hilbert_gbdt": HilbertGBDT,
    "binary_mlp": BinaryMLPBaseline,
    "hilbert_mlp": HilbertMLPBaseline,
    "binary_conv": BinaryConvBaseline,
    "binary_attention": BinaryAttentionBaseline,
    "binary_bit_mlp": BinaryBitMLPBaseline,
    "binary_bit_attention": BinaryBitAttentionBaseline,
    "lisa": LISAIndexer,
    "pca_cdf": PCACDFIndexer,
    "umap_cdf": UMAPCDFIndexer,
    "learned_kdtree": LearnedKDTree,
    "learned_grid": LearnedGrid,
    "learned_rtree": LearnedRTree,
}


def create_baseline(name: str, **kwargs) -> BaseLocationBaseline:
    """
    Instantiate a baseline by name.
    """
    name_lower = name.lower()
    if name_lower not in BASELINE_REGISTRY:
        raise ValueError(f"Unknown baseline '{name}'. Available: {list(BASELINE_REGISTRY.keys())}")
    return BASELINE_REGISTRY[name_lower](**kwargs)


__all__ = [
    "load_centroids",
    "compute_coordinate_ranges",
    "compute_hilbert_keys",
    "normalized_ranks",
    "resolve_torch_device",
    "build_btree_index",
    "BaseLocationBaseline",
    "HilbertRMI",
    "HilbertPGM",
    "HilbertGBDT",
    "BinaryAttentionBaseline",
    "BinaryMLPBaseline",
    "HilbertMLPBaseline",
    "BinaryConvBaseline",
    "LISAIndexer",
    "PCACDFIndexer",
    "UMAPCDFIndexer",
    "LearnedKDTree",
    "LearnedGrid",
    "LearnedRTree",
    "create_baseline",
    "BinaryBitMLPBaseline",
    "BinaryBitAttentionBaseline",
    "PaperHBTrie",
]
