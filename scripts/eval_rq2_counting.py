#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from rtree import index

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from model.binary_hbr import BinaryHBRBaseline  # noqa: E402
from model.location_baselines import compute_coordinate_ranges  # noqa: E402
from utils.rq2_benchmark import RQ2_HBR_TUNED_CONFIG, load_rq2_dataset, sample_real_queries, set_global_seed  # noqa: E402

PAPER_DEFAULT_SEED = 45


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RQ2 counting and bounded-scan benchmark for HBR.")
    parser.add_argument("--datasets", nargs="+", default=["OSM-NY", "OSM-SG"])
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--seed", type=int, default=PAPER_DEFAULT_SEED)
    parser.add_argument("--count-queries", type=int, default=5000)
    parser.add_argument("--count-rounds", type=int, default=3)
    parser.add_argument("--radii", nargs="+", type=float, default=[0.005, 0.01, 0.02, 0.05])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "rq2_counting")
    return parser.parse_args()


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


def measure_latency_ns(fn, queries: list[tuple[float, float, float, float]], rounds: int) -> float:
    latencies = []
    for _ in range(rounds):
        start = time.perf_counter_ns()
        for rect in queries:
            fn(rect)
        elapsed = time.perf_counter_ns() - start
        latencies.append(float(elapsed) / max(len(queries), 1))
    return float(np.median(np.asarray(latencies, dtype=np.float64)))


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    summary_rows: list[dict] = []

    for dataset in args.datasets:
        dataset_name, _, coords, _ = load_rq2_dataset(
            dataset=dataset,
            splits=args.splits,
            max_samples=args.max_samples,
            seed=args.seed,
        )
        lon_range, lat_range = compute_coordinate_ranges(coords)
        rtree_idx = build_rtree(coords)
        hbr, sorted_ids, bucket_starts = build_hbr_aux(coords)

        base_queries = sample_real_queries(coords, num_queries=args.count_queries, seed=args.seed)
        for radius in args.radii:
            rects = [rect_from_center(center, float(radius), lon_range, lat_range) for center in base_queries]

            truth_counts = np.asarray([rtree_exact_count(rtree_idx, rect) for rect in rects], dtype=np.int64)
            hbr_exact = np.asarray([hbr_exact_count(hbr, sorted_ids, bucket_starts, coords, rect) for rect in rects], dtype=np.int64)
            hbr_upper = np.asarray([hbr_upper_bound_count(hbr, rect) for rect in rects], dtype=np.int64)

            if not np.array_equal(truth_counts, hbr_exact):
                raise AssertionError(f"HBR exact count mismatch on {dataset_name} radius={radius}")

            ratio = hbr_upper.astype(np.float64) / np.maximum(truth_counts.astype(np.float64), 1.0)
            slack = (hbr_upper - truth_counts).astype(np.float64)

            summary_rows.append(
                {
                    "dataset": dataset_name,
                    "radius": float(radius),
                    "queries": int(len(rects)),
                    "mean_true_count": float(np.mean(truth_counts)),
                    "p95_true_count": float(np.percentile(truth_counts, 95)),
                    "mean_upper_ratio": float(np.mean(ratio)),
                    "p95_upper_ratio": float(np.percentile(ratio, 95)),
                    "mean_upper_slack": float(np.mean(slack)),
                    "p95_upper_slack": float(np.percentile(slack, 95)),
                    "rtree_exact_latency_ns": measure_latency_ns(lambda rect: rtree_exact_count(rtree_idx, rect), rects, args.count_rounds),
                    "hbr_exact_latency_ns": measure_latency_ns(lambda rect: hbr_exact_count(hbr, sorted_ids, bucket_starts, coords, rect), rects, args.count_rounds),
                    "hbr_upper_latency_ns": measure_latency_ns(lambda rect: hbr_upper_bound_count(hbr, rect), rects, args.count_rounds),
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "rq2_counting_summary.json"
    csv_path = args.output_dir / "rq2_counting_summary.csv"
    json_path.write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"{'Dataset':8s} {'Radius':>6} {'TrueCnt':>10} {'Upperx':>8} {'Rtree(ns)':>11} {'HBR-ex(ns)':>11} {'HBR-up(ns)':>11}")
    print("-" * 80)
    for row in summary_rows:
        print(
            f"{row['dataset']:8s} {row['radius']:6.3f} {row['mean_true_count']:10.1f} "
            f"{row['mean_upper_ratio']:8.2f} {row['rtree_exact_latency_ns']:11.1f} "
            f"{row['hbr_exact_latency_ns']:11.1f} {row['hbr_upper_latency_ns']:11.1f}"
        )
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
