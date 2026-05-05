from __future__ import annotations

import csv
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch

from model.binary_hbr import BinaryHBRBaseline
from model.location_baselines import (
    BinaryMLPBaseline,
    HilbertGBDT,
    HilbertMLPBaseline,
    HilbertPGM,
    HilbertRMI,
    LISAIndexer,
    PCACDFIndexer,
    compute_coordinate_ranges,
    compute_hilbert_keys,
    load_centroids,
    normalized_ranks,
    resolve_torch_device,
)
from utils.hilbert_encoder import HilbertEncoder


ROOT = Path(__file__).resolve().parents[1]

RQ3_HBR_TUNED_CONFIG: Dict[str, int] = {
    "num_bits": 32,
    "prefix_bits": 10,
    "threshold": 320,
    "adaptive_threshold_epochs": 12,
    "adaptive_min_split_count": 32,
}

PAPER_RQ3_MODELS: Tuple[str, ...] = (
    "Hilbert-RMI",
    "Hilbert-GBDT",
    "Hilbert-MLP",
    "Hilbert-PGM",
    "Binary-MLP",
    "LISA",
    "HBR",
)

RQ3_SUPPLEMENTARY_MODELS: Tuple[str, ...] = (
    "Hilbert-PGM",
)

HBR_ABLATION_MODELS: Tuple[str, ...] = (
    "HBR-Learned",
    "HBR-Fixed-128",
    "HBR-Fixed-256",
    "HBR-Fixed-512",
)

DATASET_DIR_MAP: Dict[str, str] = {
    "OSM-NY": "newyork_nonpoint",
    "NY": "newyork_nonpoint",
    "NEWYORK": "newyork_nonpoint",
    "OSM-SG": "singapore_nonpoint",
    "SG": "singapore_nonpoint",
    "SINGAPORE": "singapore_nonpoint",
}


@dataclass
class LocationBenchmarkResult:
    dataset: str
    model: str
    samples: int
    cdf_mae: float
    avg_rank_error: float
    p95_rank_error: float
    latency_ns: float
    build_seconds: float


@dataclass
class RQ3SubsetInfo:
    dataset: str
    data_dir: Path
    coords: np.ndarray
    ids: List[str]
    split_totals: Dict[str, int]
    split_samples: Dict[str, int]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _validate_rq3_coords_ids(coords: np.ndarray, ids: Sequence[str], label: str) -> np.ndarray:
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{label} coords must have shape (N, 2), got {arr.shape}")
    if arr.shape[0] != len(ids):
        raise ValueError(f"{label} coords/id length mismatch: {arr.shape[0]} vs {len(ids)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} coords contain non-finite values")
    if len(ids) != len(set(str(x) for x in ids)):
        raise ValueError(f"{label} ids contain duplicates")
    return arr


def resolve_dataset_dir(dataset: str, data_root: Path | None = None) -> Tuple[str, Path]:
    root = data_root if data_root is not None else ROOT / "data"
    ds = str(dataset).strip()
    candidate = Path(ds)
    if candidate.exists():
        return candidate.name, candidate

    key = ds.upper().replace("_", "-")
    mapped = DATASET_DIR_MAP.get(key)
    if mapped is None:
        raise ValueError(f"Unknown dataset '{dataset}'. Expected one of {sorted(DATASET_DIR_MAP)} or a data directory path.")
    display = "OSM-NY" if mapped.startswith("newyork") else "OSM-SG"
    return display, root / mapped


def _count_centroid_records(data_path: Path) -> int:
    count = 0
    if not data_path.exists():
        return 0
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("centroid") is None or record.get("id") is None:
                continue
            count += 1
    return count


def _normalize_allowed_types(allowed_types: Sequence[str] | None) -> set[str] | None:
    if allowed_types is None:
        return None
    normalized = {str(t).strip() for t in allowed_types if str(t).strip()}
    return normalized or None


def _count_centroid_records_filtered(data_path: Path, allowed_types: set[str] | None = None) -> int:
    count = 0
    if not data_path.exists():
        return 0
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if allowed_types is not None and record.get("type") not in allowed_types:
                continue
            if record.get("centroid") is None or record.get("id") is None:
                continue
            count += 1
    return count


def _load_centroids_filtered(
    data_dir: Path,
    *,
    splits: Sequence[str] = ("train", "val", "test"),
    max_samples: int | None = None,
    seed: int = 42,
    allowed_types: set[str] | None = None,
) -> Tuple[np.ndarray, List[str]]:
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
                if allowed_types is not None and record.get("type") not in allowed_types:
                    continue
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

    return np.asarray(coords, dtype=np.float64), ids


def load_rq3_dataset(
    dataset: str,
    data_root: Path | None = None,
    splits: Sequence[str] = ("train", "val", "test"),
    max_samples: int | None = None,
    seed: int = 42,
    allowed_types: Sequence[str] | None = None,
) -> Tuple[str, Path, np.ndarray, List[str]]:
    display_name, data_dir = resolve_dataset_dir(dataset, data_root)
    allowed_type_set = _normalize_allowed_types(allowed_types)
    if allowed_type_set is None:
        coords, ids = load_centroids(data_dir=data_dir, splits=splits, max_samples=max_samples, seed=seed)
    else:
        coords, ids = _load_centroids_filtered(
            data_dir=data_dir,
            splits=splits,
            max_samples=max_samples,
            seed=seed,
            allowed_types=allowed_type_set,
        )
    if coords.size == 0:
        raise RuntimeError(f"No centroid data found under {data_dir} for splits={list(splits)}")
    coords = _validate_rq3_coords_ids(coords.astype(np.float64, copy=False), ids, f"RQ3 dataset {display_name}")
    return display_name, data_dir, coords, ids


def load_rq3_fractional_dataset(
    dataset: str,
    *,
    sample_frac: float,
    data_root: Path | None = None,
    splits: Sequence[str] = ("train", "val", "test"),
    seed: int = 42,
    allowed_types: Sequence[str] | None = None,
) -> RQ3SubsetInfo:
    if not (0.0 < float(sample_frac) <= 1.0):
        raise ValueError(f"sample_frac must be in (0, 1], got {sample_frac}")

    display_name, data_dir = resolve_dataset_dir(dataset, data_root)
    allowed_type_set = _normalize_allowed_types(allowed_types)
    split_totals: Dict[str, int] = {}
    split_samples: Dict[str, int] = {}
    coords_parts: List[np.ndarray] = []
    ids: List[str] = []

    for split_idx, split_name in enumerate(splits):
        data_path = data_dir / f"{split_name}.jsonl"
        total = _count_centroid_records_filtered(data_path, allowed_types=allowed_type_set)
        if total <= 0:
            continue
        split_totals[split_name] = int(total)
        sample_n = min(total, max(1, int(round(total * float(sample_frac)))))
        split_samples[split_name] = int(sample_n)
        if allowed_type_set is None:
            split_coords, split_ids = load_centroids(
                data_dir=data_dir,
                splits=[split_name],
                max_samples=sample_n,
                seed=seed + split_idx,
            )
        else:
            split_coords, split_ids = _load_centroids_filtered(
                data_dir=data_dir,
                splits=[split_name],
                max_samples=sample_n,
                seed=seed + split_idx,
                allowed_types=allowed_type_set,
            )
        if len(split_coords) == 0:
            continue
        coords_parts.append(np.asarray(split_coords, dtype=np.float64))
        ids.extend(split_ids)

    if not coords_parts:
        raise RuntimeError(f"No centroid data found under {data_dir} for splits={list(splits)}")

    coords = np.concatenate(coords_parts, axis=0)
    coords = _validate_rq3_coords_ids(coords.astype(np.float64, copy=False), ids, f"RQ3 subset {display_name}")
    return RQ3SubsetInfo(
        dataset=display_name,
        data_dir=data_dir,
        coords=coords,
        ids=ids,
        split_totals=split_totals,
        split_samples=split_samples,
    )


def canonical_model_name(name: str) -> str:
    key = name.strip().lower().replace("_", "-")
    aliases = {
        "hilbert-rmi": "Hilbert-RMI",
        "hilbert-gbdt": "Hilbert-GBDT",
        "hilbert-mlp": "Hilbert-MLP",
        "hilbert-pgm": "Hilbert-PGM",
        "binary-mlp": "Binary-MLP",
        "lisa": "LISA",
        "pca-cdf": "PCA-CDF",
        "hbr": "HBR",
        "hbr-learned": "HBR-Learned",
        "hbr-fixed-128": "HBR-Fixed-128",
        "hbr-fixed-256": "HBR-Fixed-256",
        "hbr-fixed-512": "HBR-Fixed-512",
        "fixed-128": "HBR-Fixed-128",
        "fixed-256": "HBR-Fixed-256",
        "fixed-512": "HBR-Fixed-512",
        "learned": "HBR-Learned",
    }
    if key not in aliases:
        raise ValueError(f"Unknown RQ3 model '{name}'")
    return aliases[key]


def build_paper_rq3_model(name: str, device: str = "auto", show_progress: bool = False):
    canonical = canonical_model_name(name)
    resolved_device = str(resolve_torch_device(device))

    if canonical == "Hilbert-RMI":
        return HilbertRMI(num_buckets=64, router_degree=2, num_bits=32)
    if canonical == "Hilbert-GBDT":
        return HilbertGBDT(num_bits=32, n_estimators=100, max_depth=8)
    if canonical == "Hilbert-MLP":
        return HilbertMLPBaseline(
            num_bits=32,
            hidden_dim=128,
            dropout=0.0,
            epochs=100,
            patience=15,
            batch_size=128,
            lr=1e-3,
            device=resolved_device,
            predict_batch_size=16384,
            show_progress=show_progress,
        )
    if canonical == "Hilbert-PGM":
        return HilbertPGM(
            epsilon=1e-3,
            min_segment_size=64,
            num_bits=32,
            show_progress=show_progress,
        )
    if canonical == "Binary-MLP":
        return BinaryMLPBaseline(
            num_bits=32,
            d_model=128,
            dropout=0.0,
            epochs=100,
            patience=15,
            batch_size=128,
            lr=1e-3,
            device=resolved_device,
            predict_batch_size=16384,
            show_progress=show_progress,
        )
    if canonical == "LISA":
        return LISAIndexer(n_parts_each_dim=128, n_piecewise_models=512, sigma=64)
    if canonical == "PCA-CDF":
        return PCACDFIndexer(whiten=False)
    if canonical == "HBR":
        return BinaryHBRBaseline(
            num_bits=RQ3_HBR_TUNED_CONFIG["num_bits"],
            prefix_bits=RQ3_HBR_TUNED_CONFIG["prefix_bits"],
            threshold=RQ3_HBR_TUNED_CONFIG["threshold"],
            adaptive_threshold=True,
            adaptive_threshold_epochs=RQ3_HBR_TUNED_CONFIG["adaptive_threshold_epochs"],
            adaptive_min_split_count=RQ3_HBR_TUNED_CONFIG["adaptive_min_split_count"],
        )
    raise ValueError(f"Unsupported paper RQ3 model '{name}'")


def build_hbr_ablation_model(name: str):
    canonical = canonical_model_name(name)
    if canonical == "HBR-Learned":
        return BinaryHBRBaseline(
            num_bits=RQ3_HBR_TUNED_CONFIG["num_bits"],
            prefix_bits=RQ3_HBR_TUNED_CONFIG["prefix_bits"],
            threshold=RQ3_HBR_TUNED_CONFIG["threshold"],
            adaptive_threshold=True,
            adaptive_threshold_epochs=RQ3_HBR_TUNED_CONFIG["adaptive_threshold_epochs"],
            adaptive_min_split_count=RQ3_HBR_TUNED_CONFIG["adaptive_min_split_count"],
        )
    if canonical == "HBR-Fixed-128":
        return BinaryHBRBaseline(num_bits=32, prefix_bits=10, threshold=128)
    if canonical == "HBR-Fixed-256":
        return BinaryHBRBaseline(num_bits=32, prefix_bits=10, threshold=256)
    if canonical == "HBR-Fixed-512":
        return BinaryHBRBaseline(num_bits=32, prefix_bits=10, threshold=512)
    raise ValueError(f"Unsupported HBR ablation model '{name}'")


def make_hilbert_encoder(coords: np.ndarray, num_bits: int = 32) -> HilbertEncoder:
    lon_range, lat_range = compute_coordinate_ranges(coords)
    return HilbertEncoder(
        num_bits=num_bits,
        lon_range=lon_range,
        lat_range=lat_range,
        validate_inputs=False,
    )


def sample_real_queries(coords: np.ndarray, num_queries: int, seed: int = 42) -> np.ndarray:
    if num_queries <= 0:
        raise ValueError("num_queries must be positive")
    if len(coords) == 0:
        raise ValueError("coords must be non-empty")
    rng = np.random.default_rng(seed)
    replace = num_queries > len(coords)
    indices = rng.choice(len(coords), size=num_queries, replace=replace)
    return coords[indices].astype(np.float64, copy=True)


def compute_truth_cdf_for_model(model, coords: np.ndarray) -> np.ndarray:
    if isinstance(model, LISAIndexer):
        x = coords[:, 0].astype(np.float64)
        y = coords[:, 1].astype(np.float64)
        mapping = model._monotone_mapping(x, y)
        return normalized_ranks(mapping.astype(np.float64))

    if isinstance(model, BinaryHBRBaseline):
        if model.hilbert is None:
            raise RuntimeError("HBR must have a fitted Hilbert encoder before evaluation")
        keys = model.hilbert.encode_batch(coords).astype(np.float64)
        return normalized_ranks(keys)

    lon_range = getattr(model, "lon_range", None)
    lat_range = getattr(model, "lat_range", None)
    num_bits = int(getattr(model, "num_bits", 32))
    keys = compute_hilbert_keys(
        coords,
        num_bits=num_bits,
        lon_range=lon_range,
        lat_range=lat_range,
    ).astype(np.float64)
    return normalized_ranks(keys)


def measure_lookup_latency_ns(model, query_coords: np.ndarray, rounds: int = 5) -> float:
    if rounds <= 0:
        raise ValueError("rounds must be positive")
    warmup = query_coords[: min(len(query_coords), 2048)]
    if len(warmup) > 0:
        model.predict(warmup)
    latencies = []
    for _ in range(rounds):
        start_ns = time.perf_counter_ns()
        model.predict(query_coords)
        elapsed_ns = time.perf_counter_ns() - start_ns
        latencies.append(float(elapsed_ns) / max(len(query_coords), 1))
    return float(np.median(np.asarray(latencies, dtype=np.float64)))


def benchmark_location_model(
    model_name: str,
    model,
    coords: np.ndarray,
    ids: Sequence[str],
    latency_queries: np.ndarray,
    latency_rounds: int = 5,
) -> LocationBenchmarkResult:
    coords = _validate_rq3_coords_ids(coords, ids, f"RQ3 benchmark {model_name}")
    latency_queries = np.asarray(latency_queries, dtype=np.float64)
    if latency_queries.ndim != 2 or latency_queries.shape[1] != 2:
        raise ValueError(f"RQ3 latency queries must have shape (Q, 2), got {latency_queries.shape}")
    if not np.all(np.isfinite(latency_queries)):
        raise ValueError("RQ3 latency queries contain non-finite values")
    start = time.perf_counter()
    model.fit(coords, ids)
    build_seconds = time.perf_counter() - start

    preds = np.asarray(model.predict(coords), dtype=np.float64).ravel()
    truth = compute_truth_cdf_for_model(model, coords)
    abs_err = np.abs(preds - truth)
    rank_err = abs_err * len(coords)

    return LocationBenchmarkResult(
        dataset="",
        model=canonical_model_name(model_name),
        samples=int(len(coords)),
        cdf_mae=float(np.mean(abs_err)),
        avg_rank_error=float(np.mean(rank_err)),
        p95_rank_error=float(np.percentile(rank_err, 95)),
        latency_ns=measure_lookup_latency_ns(model, latency_queries, rounds=latency_rounds),
        build_seconds=float(build_seconds),
    )


def write_results_json(path: Path, rows: Sequence[LocationBenchmarkResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(row) for row in rows]
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_results_csv(path: Path, rows: Sequence[LocationBenchmarkResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "model",
                "samples",
                "cdf_mae",
                "avg_rank_error",
                "p95_rank_error",
                "latency_ns",
                "build_seconds",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def format_results_table(rows: Iterable[LocationBenchmarkResult]) -> str:
    lines = []
    header = (
        f"{'Dataset':<8} {'Model':<14} "
        f"{'CDF MAE':>12} {'Avg Rank':>12} {'P95 Rank':>12} {'Latency(ns)':>14} {'Build(s)':>10}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for row in rows:
        lines.append(
            f"{row.dataset:<8} {row.model:<14} "
            f"{row.cdf_mae:>12.2e} {row.avg_rank_error:>12.1f} {row.p95_rank_error:>12.1f} "
            f"{row.latency_ns:>14.1f} {row.build_seconds:>10.2f}"
        )
    return "\n".join(lines)
