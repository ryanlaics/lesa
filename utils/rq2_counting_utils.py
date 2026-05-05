from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from rtree import index

from model.binary_hbr import BinaryHBRBaseline
from model.location_baselines import compute_coordinate_ranges
from utils.rq2_benchmark import RQ2_HBR_TUNED_CONFIG


@dataclass
class SpatialCountModel:
    coef: np.ndarray
    lon_range: tuple[float, float]
    lat_range: tuple[float, float]
    bins: int


def build_rtree(coords: np.ndarray) -> index.Index:
    idx = index.Index()
    for i, (x, y) in enumerate(coords):
        idx.insert(int(i), (float(x), float(y), float(x), float(y)))
    return idx


def build_hbr_aux(coords: np.ndarray) -> tuple[BinaryHBRBaseline, np.ndarray, np.ndarray]:
    hbr = BinaryHBRBaseline(
        num_bits=RQ2_HBR_TUNED_CONFIG["num_bits"],
        prefix_bits=RQ2_HBR_TUNED_CONFIG["prefix_bits"],
        threshold=RQ2_HBR_TUNED_CONFIG["threshold"],
        adaptive_threshold=True,
        adaptive_threshold_epochs=RQ2_HBR_TUNED_CONFIG["adaptive_threshold_epochs"],
        adaptive_min_split_count=RQ2_HBR_TUNED_CONFIG["adaptive_min_split_count"],
    )
    hbr.fit(coords)
    keys = hbr.hilbert.encode_batch(coords).astype(np.uint64)
    order = np.argsort(keys, kind="mergesort")
    sorted_ids = order.astype(np.int32, copy=False)
    bucket_starts = np.zeros(hbr.num_buckets, dtype=np.int32)
    csum = 0
    for bucket_id in range(hbr.num_buckets):
        bucket_starts[bucket_id] = csum
        csum += int(hbr.bucket_counts[bucket_id])
    return hbr, sorted_ids, bucket_starts


def rect_from_center(
    center: np.ndarray,
    radius: float,
    lon_range: tuple[float, float],
    lat_range: tuple[float, float],
) -> tuple[float, float, float, float]:
    cx, cy = center
    lon_span = float(lon_range[1] - lon_range[0])
    lat_span = float(lat_range[1] - lat_range[0])
    dx = float(radius) * lon_span
    dy = float(radius) * lat_span
    min_x = max(float(lon_range[0]), float(cx) - dx)
    max_x = min(float(lon_range[1]), float(cx) + dx)
    min_y = max(float(lat_range[0]), float(cy) - dy)
    max_y = min(float(lat_range[1]), float(cy) + dy)
    return (
        min(min_x, max_x),
        min(min_y, max_y),
        max(min_x, max_x),
        max(min_y, max_y),
    )


def covered_bucket_ids(hbr: BinaryHBRBaseline, rect: tuple[float, float, float, float]) -> list[int]:
    min_x, min_y, max_x, max_y = rect
    prefix_bits = int(hbr.prefix_bits)
    grid_n = 1 << (prefix_bits // 2)
    shift = hbr.num_bits - prefix_bits
    lon_min, lon_max = map(float, hbr.hilbert.lon_range)
    lat_min, lat_max = map(float, hbr.hilbert.lat_range)
    lon_span = max(lon_max - lon_min, 1e-12)
    lat_span = max(lat_max - lat_min, 1e-12)

    norm_min_x = np.clip((min_x - lon_min) / lon_span, 0.0, 1.0)
    norm_max_x = np.clip((max_x - lon_min) / lon_span, 0.0, 1.0)
    norm_min_y = np.clip((min_y - lat_min) / lat_span, 0.0, 1.0)
    norm_max_y = np.clip((max_y - lat_min) / lat_span, 0.0, 1.0)

    gx_min = min(int(np.floor(norm_min_x * grid_n)), grid_n - 1)
    gx_max = min(int(np.floor(norm_max_x * grid_n)), grid_n - 1)
    gy_min = min(int(np.floor(norm_min_y * grid_n)), grid_n - 1)
    gy_max = min(int(np.floor(norm_max_y * grid_n)), grid_n - 1)
    bucket_ids: set[int] = set()
    for gy in range(gy_min, gy_max + 1):
        by = lat_min + ((gy + 0.5) / grid_n) * lat_span
        for gx in range(gx_min, gx_max + 1):
            bx = lon_min + ((gx + 0.5) / grid_n) * lon_span
            key = int(hbr.hilbert.encode(bx, by))
            bucket_ids.add(int(key) >> shift)
    return sorted(bucket_ids)


def hbr_upper_bound_count(hbr: BinaryHBRBaseline, rect: tuple[float, float, float, float]) -> int:
    bucket_ids = covered_bucket_ids(hbr, rect)
    return int(sum(int(hbr.bucket_counts[b]) for b in bucket_ids))


def hbr_exact_count(
    hbr: BinaryHBRBaseline,
    sorted_ids: np.ndarray,
    bucket_starts: np.ndarray,
    coords: np.ndarray,
    rect: tuple[float, float, float, float],
) -> int:
    min_x, min_y, max_x, max_y = rect
    total = 0
    for bucket_id in covered_bucket_ids(hbr, rect):
        cnt = int(hbr.bucket_counts[bucket_id])
        if cnt <= 0:
            continue
        start = int(bucket_starts[bucket_id])
        end = start + cnt
        ids = sorted_ids[start:end]
        cand = coords[ids]
        mask = (
            (cand[:, 0] >= min_x)
            & (cand[:, 0] <= max_x)
            & (cand[:, 1] >= min_y)
            & (cand[:, 1] <= max_y)
        )
        total += int(np.count_nonzero(mask))
    return total


def rtree_exact_count(rtree_idx: index.Index, rect: tuple[float, float, float, float]) -> int:
    return sum(1 for _ in rtree_idx.intersection(rect))


def measure_latency_ns(fn: Callable[[tuple[float, float, float, float]], float | int], queries: list[tuple[float, float, float, float]], rounds: int) -> float:
    latencies = []
    for _ in range(int(rounds)):
        start = time.perf_counter_ns()
        for rect in queries:
            fn(rect)
        elapsed = time.perf_counter_ns() - start
        latencies.append(float(elapsed) / max(len(queries), 1))
    return float(np.median(np.asarray(latencies, dtype=np.float64)))


def fit_spatial_count_model(coords: np.ndarray, bins: int = 100) -> SpatialCountModel:
    lon_range, lat_range = compute_coordinate_ranges(coords)
    density_grid, xedges, yedges = np.histogram2d(
        coords[:, 0],
        coords[:, 1],
        bins=int(bins),
        range=[lon_range, lat_range],
    )
    x_centers = (xedges[:-1] + xedges[1:]) * 0.5
    y_centers = (yedges[:-1] + yedges[1:]) * 0.5
    xx, yy = np.meshgrid(x_centers, y_centers, indexing="ij")
    x = xx.reshape(-1)
    y = yy.reshape(-1)
    cell_area = (xedges[1] - xedges[0]) * (yedges[1] - yedges[0])
    target = (density_grid.reshape(-1) / max(cell_area, 1e-12)).astype(np.float64)
    feats = np.stack(
        [
            np.ones_like(x),
            x,
            y,
            x * y,
            x * x,
            y * y,
        ],
        axis=1,
    ).astype(np.float64)
    reg = 1e-6
    a = feats.T @ feats + reg * np.eye(feats.shape[1], dtype=np.float64)
    b = feats.T @ target
    coef = np.linalg.solve(a, b)
    return SpatialCountModel(
        coef=coef,
        lon_range=(float(lon_range[0]), float(lon_range[1])),
        lat_range=(float(lat_range[0]), float(lat_range[1])),
        bins=int(bins),
    )


def predict_spatial_density(model: SpatialCountModel, x: float, y: float) -> float:
    feat = np.array([1.0, x, y, x * y, x * x, y * y], dtype=np.float64)
    pred = float(feat @ model.coef)
    return max(pred, 0.0)


def rect_area(rect: tuple[float, float, float, float]) -> float:
    min_x, min_y, max_x, max_y = rect
    return max(float(max_x - min_x), 0.0) * max(float(max_y - min_y), 0.0)


def density_estimated_count(model: SpatialCountModel, rect: tuple[float, float, float, float]) -> float:
    min_x, min_y, max_x, max_y = rect
    cx = 0.5 * (float(min_x) + float(max_x))
    cy = 0.5 * (float(min_y) + float(max_y))
    density = predict_spatial_density(model, cx, cy)
    return float(density * rect_area(rect))
