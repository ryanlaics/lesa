"""Shared rank and coordinate utilities required by HBR."""
import numpy as np
from typing import Optional, Tuple

class BaseLocationBaseline:
    def __init__(self):
        self._trained = False
    @property
    def is_trained(self):
        return self._trained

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
