#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from geoshape_core import FusedJointBaseline, GeoShapeSystem, RTreeRefineBaseline  # noqa: E402
from utils.experiment_data import load_joint_query_dataset, load_named_joint_query_dataset  # noqa: E402
from utils.rq1_workload import (  # noqa: E402
    generate_mixed_regime_queries,
    generate_uniform_query_manifest,
    load_workload_manifest,
    materialize_queries_from_manifest,
    parse_bucket_specs_json,
    save_workload_manifest,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

N_LIMIT = 200000
NUM_QUERIES = 1000
DEFAULT_WORKLOAD_MODE = "mixed_regime"
TOP_K = 10
FUSED_JOINT_PROBE_BUDGET = 1000


def set_single_thread() -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def build_workload_queries(geo_system: GeoShapeSystem, args: argparse.Namespace) -> tuple[list[dict], list[dict], dict]:
    if args.workload_manifest:
        payload = load_workload_manifest(args.workload_manifest)
        queries, manifest_rows = materialize_queries_from_manifest(geo_system, payload["queries"], allow_missing=False)
        return queries, manifest_rows, dict(payload.get("metadata", {}))

    if args.workload_mode == "uniform":
        manifest_rows = generate_uniform_query_manifest(
            geo_system,
            num_queries=args.queries,
            seed=args.seed,
            radius_lo=args.uniform_radius_min,
            radius_hi=args.uniform_radius_max,
        )
        metadata = {
            "workload_mode": "uniform",
            "queries": int(args.queries),
            "radius_min": float(args.uniform_radius_min),
            "radius_max": float(args.uniform_radius_max),
        }
    elif args.workload_mode == "mixed_regime":
        bucket_specs = parse_bucket_specs_json(args.bucket_specs_json)
        manifest_rows = generate_mixed_regime_queries(geo_system, bucket_specs=bucket_specs, seed=args.seed)
        metadata = {
            "workload_mode": "mixed_regime",
            "bucket_specs": bucket_specs,
            "queries": int(sum(int(spec["count"]) for spec in bucket_specs)),
        }
    else:
        raise ValueError(f"Unsupported workload mode: {args.workload_mode}")

    if args.save_workload_manifest:
        save_workload_manifest(args.save_workload_manifest, manifest_rows, metadata=metadata)

    queries, manifest_rows = materialize_queries_from_manifest(geo_system, manifest_rows, allow_missing=False)
    return queries, manifest_rows, metadata



def summarize_strategy(
    dataset: str,
    strategy: str,
    latencies_ms: list[float],
    recall_at_10: float | None,
    regret_ms: float | None,
    selection: dict | None,
    oracle_agreement_pct: float | None = None,
) -> dict:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    row = {
        "dataset": dataset,
        "strategy": strategy,
        "median_ms": float(np.median(arr)) if len(arr) else float("nan"),
        "mean_ms": float(np.mean(arr)) if len(arr) else float("nan"),
        "p95_ms": float(np.percentile(arr, 95)) if len(arr) else float("nan"),
        "recall@10": recall_at_10,
        "regret_ms": regret_ms,
        "loc_pct": None,
        "shape_pct": None,
        "oracle_agreement_pct": oracle_agreement_pct,
    }
    if selection is not None:
        row["loc_pct"] = float(selection["Loc"])
        row["shape_pct"] = float(selection["Shape"])
    return row


def summarize_quality_strategy(dataset: str, strategy: str, rows: list[dict]) -> dict:
    latency = np.asarray([r["latency_ms"] for r in rows], dtype=np.float64)
    recall = np.asarray([r["recall@10"] for r in rows], dtype=np.float64)
    top1 = np.asarray([r["top1_hit"] for r in rows], dtype=np.float64)
    mrr = np.asarray([r["mrr_top1"] for r in rows], dtype=np.float64)
    top3 = np.asarray([r["top3_coverage"] for r in rows], dtype=np.float64)
    ndcg = np.asarray([r["ndcg@10"] for r in rows], dtype=np.float64)
    eligible = [r for r in rows if r["gt_count"] >= TOP_K]
    incomplete = [r for r in eligible if r["returned_count"] < TOP_K]
    completion = 100.0 * sum(r["returned_count"] >= TOP_K for r in eligible) / max(len(eligible), 1)
    return {
        "dataset": dataset,
        "strategy": strategy,
        "mean_ms": float(np.mean(latency)) if len(latency) else float("nan"),
        "recall@10": float(np.mean(recall)) if len(recall) else float("nan"),
        "mean_top1_hit": float(np.mean(top1)) if len(top1) else float("nan"),
        "mean_mrr_top1": float(np.mean(mrr)) if len(mrr) else float("nan"),
        "mean_top3_coverage": float(np.mean(top3)) if len(top3) else float("nan"),
        "mean_ndcg@10": float(np.mean(ndcg)) if len(ndcg) else float("nan"),
        "completion@10": completion,
        "underfilled_pct": 100.0 - completion,
        "mean_missing_if_incomplete": mean_or_nan([TOP_K - r["returned_count"] for r in incomplete]) if incomplete else 0.0,
    }


def summarize_aqo_audit(dataset: str, bucket: str, rows: list[dict]) -> dict:
    total_ms = [row["total_ms"] for row in rows]
    plan_ms = [row["plan_ms"] for row in rows]
    plan_pct = [row["plan_pct"] for row in rows]
    recall = [row["recall@10"] for row in rows]
    top1 = [row["top1_hit"] for row in rows]
    mrr = [row["mrr_top1"] for row in rows]
    top3 = [row["top3_coverage"] for row in rows]
    eligible = [row for row in rows if row["gt_count"] >= TOP_K]
    incomplete = [row for row in eligible if row["returned_count"] < TOP_K]
    completion = 100.0 * sum(r["returned_count"] >= TOP_K for r in eligible) / max(len(eligible), 1)
    return {
        "dataset": dataset,
        "radius_bucket": bucket,
        "queries": int(len(rows)),
        "median_total_ms": percentile_or_nan(total_ms, 50),
        "mean_total_ms": mean_or_nan(total_ms),
        "median_plan_ms": percentile_or_nan(plan_ms, 50),
        "mean_plan_ms": mean_or_nan(plan_ms),
        "p95_plan_ms": percentile_or_nan(plan_ms, 95),
        "mean_plan_pct": mean_or_nan(plan_pct),
        "p95_plan_pct": percentile_or_nan(plan_pct, 95),
        "mean_recall@10": mean_or_nan(recall),
        "mean_top1_hit": mean_or_nan(top1),
        "mean_mrr_top1": mean_or_nan(mrr),
        "mean_top3_coverage": mean_or_nan(top3),
        "eligible_fullk_pct": 100.0 * len(eligible) / max(len(rows), 1),
        "completion@10": completion,
        "underfilled_pct": 100.0 - completion,
        "mean_missing_if_incomplete": mean_or_nan([TOP_K - row["returned_count"] for row in incomplete]) if incomplete else 0.0,
        "loc_pct": 100.0 * sum(1 for row in rows if row["adaptive_route"] == "loc") / max(len(rows), 1),
        "shape_pct": 100.0 * sum(1 for row in rows if row["adaptive_route"] == "shape") / max(len(rows), 1),
        "fallback_pct": 100.0 * sum(1 for row in rows if row["fallback_triggered"]) / max(len(rows), 1),
    }


def summarize_bucket_rows(dataset: str, bucket: str, rows: list[dict]) -> dict:
    return {
        "dataset": dataset,
        "radius_bucket": bucket,
        "queries": int(len(rows)),
        "static_loc_mean_ms": mean_or_nan([r["static_loc_ms"] for r in rows]),
        "static_shape_mean_ms": mean_or_nan([r["static_shape_ms"] for r in rows]),
        "adaptive_mean_ms": mean_or_nan([r["adaptive_ms"] for r in rows]),
        "oracle_mean_ms": mean_or_nan([r["oracle_ms"] for r in rows]),
        "loc_pct": 100.0 * sum(1 for r in rows if r["adaptive_route"] == "loc") / max(len(rows), 1),
        "shape_pct": 100.0 * sum(1 for r in rows if r["adaptive_route"] == "shape") / max(len(rows), 1),
        "oracle_shape_pct": 100.0 * sum(1 for r in rows if r["oracle_route"] == "shape") / max(len(rows), 1),
        "adaptive_oracle_agreement_pct": 100.0 * sum(r["adaptive_agrees_oracle"] for r in rows) / max(len(rows), 1),
        "adaptive_regret_ms": mean_or_nan([r["adaptive_regret_ms"] for r in rows]),
    }


def oracle_regret_ms(adaptive_ms: float, static_loc_ms: float, static_shape_ms: float) -> float:
    return max(0.0, float(adaptive_ms) - min(float(static_loc_ms), float(static_shape_ms)))


def ndcg_at_k(result_ids: list[int], gt_ids: list[int], k: int = TOP_K) -> float:
    if not gt_ids:
        return 1.0 if not result_ids else 0.0
    gt_topk = [int(rid) for rid in gt_ids[:k]]
    relevance = {rid: float(k - idx) for idx, rid in enumerate(gt_topk)}
    dcg = 0.0
    for rank, rid in enumerate([int(x) for x in result_ids[:k]], start=1):
        gain = relevance.get(rid, 0.0)
        if gain > 0.0:
            dcg += gain / np.log2(rank + 1.0)
    ideal = 0.0
    for rank, rid in enumerate(gt_topk, start=1):
        ideal += relevance[rid] / np.log2(rank + 1.0)
    if ideal <= 0.0:
        return 0.0
    return float(dcg / ideal)


def mean_or_nan(values: list[float]) -> float:
    if not values:
        return float("nan")
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def percentile_or_nan(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def load_rq1_bundle(
    dataset_name: str,
    *,
    limit: int,
    split: str,
    device: str,
    weights_path: str | None,
    full_data_dir: str | None,
    shape_data_dir: str | None,
    shape_types: list[str],
    dataset_label: str | None,
) -> tuple[str, dict[str, object]]:
    if full_data_dir or shape_data_dir:
        if not full_data_dir or not shape_data_dir:
            raise ValueError("Custom RQ1 runs require both --full-data-dir and --shape-data-dir")
        display_name = dataset_label or dataset_name
        bundle = load_joint_query_dataset(
            full_data_dir,
            shape_data_dir,
            shape_types=set(shape_types),
            limit=limit,
            split=split,
            device=device,
            weights_path=weights_path,
        )
        return display_name, bundle
    return dataset_name, load_named_joint_query_dataset(
        dataset_name,
        limit=limit,
        split=split,
        device=device,
        weights_path=weights_path,
    )


def build_geo_system(bundle: dict[str, object], args: argparse.Namespace, seed: int) -> GeoShapeSystem:
    return GeoShapeSystem(
        bundle["shape_ids"],
        bundle["shapes"],
        bundle["shape_locs"],
        all_ids=bundle["all_ids"],
        all_locs=bundle["all_locs"],
        seed=seed,
        adaptive_cardinality_threshold=args.adaptive_cardinality_threshold,
        adaptive_tau_fraction=args.adaptive_tau_fraction,
        adaptive_ratio_threshold=args.adaptive_ratio_threshold,
        adaptive_sigma_ratio=args.adaptive_sigma_ratio,
        adaptive_k_cap_multiplier=args.adaptive_k_cap_multiplier,
        adaptive_cost_calibration_queries=args.adaptive_cost_calibration_queries,
        adaptive_cost_regularization=args.adaptive_cost_regularization,
        adaptive_cost_shape_penalty_ms=args.adaptive_cost_shape_penalty_ms,
        adaptive_hbr_refine_margin_ms=args.adaptive_hbr_refine_margin_ms,
        shape_search_ef_floor=getattr(args, "shape_search_ef_floor", 200),
        adaptive_head_guard_results=getattr(args, "adaptive_head_guard_results", 0),
        adaptive_shape_fallback=getattr(args, "adaptive_shape_fallback", False),
        adaptive_shape_fallback_min_results=getattr(args, "adaptive_shape_fallback_min_results", None),
        adaptive_shape_filter_guard=getattr(args, "adaptive_shape_filter_guard", 0),
        adaptive_shape_filtered_ceiling=getattr(args, "adaptive_shape_filtered_ceiling", 0),
        adaptive_hbr_bucket_ceiling=getattr(args, "adaptive_hbr_bucket_ceiling", 0),
    )


def evaluate_dataset(dataset_name: str, args: argparse.Namespace) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict], list[dict]]:
    display_name, bundle = load_rq1_bundle(
        dataset_name,
        limit=args.limit,
        split=args.split,
        device=args.device,
        weights_path=args.weights_path,
        full_data_dir=args.full_data_dir,
        shape_data_dir=args.shape_data_dir,
        shape_types=args.shape_types,
        dataset_label=args.dataset_label,
    )
    geo_system = build_geo_system(bundle, args, seed=args.seed)
    rtree_refine = RTreeRefineBaseline(
        bundle["shape_ids"],
        bundle["shape_locs"],
        all_ids=bundle["all_ids"],
        all_locs=bundle["all_locs"],
        all_poly_bounds=bundle["all_poly_bounds"],
        shapes=bundle["shapes"],
    )
    fused_joint = FusedJointBaseline(
        bundle["shape_ids"],
        bundle["shapes"],
        bundle["shape_locs"],
        probe_budget=FUSED_JOINT_PROBE_BUDGET,
    )
    queries, manifest_rows, workload_meta = build_workload_queries(geo_system, args)
    geo_system.reset_stats()

    latencies = {
        "RTree-Refine": [],
        "Fused-Joint": [],
        "Static-Loc": [],
        "Static-Shape": [],
        "Adaptive": [],
        "Oracle": [],
    }
    quality_rows_by_strategy: dict[str, list[dict]] = {
        "RTree-Refine": [],
        "Fused-Joint": [],
        "Static-Loc": [],
        "Static-Shape": [],
        "AQO": [],
        "Oracle": [],
    }
    regret_samples = []
    detail_rows = []
    route_counts = {"Adaptive": {"Loc": 0, "Shape": 0}}
    oracle_agreements = []
    aqo_audit_rows = []
    bucket_groups: dict[str, list[dict]] = {}
    for q, manifest_row in zip(queries, manifest_rows):
        query_idx = int(manifest_row["query_idx"])
        gt_ids = list(geo_system.get_ground_truth(q["shape"], q["rect"], k=TOP_K))
        gt_set = set(gt_ids)
        gt_count = len(gt_ids)

        def make_quality(result_ids: list[int]) -> dict[str, float]:
            ranked = [int(rid) for rid in result_ids]
            hits = sum(1 for rid in ranked if rid in gt_set)
            recall = hits / float(TOP_K)
            top1_hit = 0.0
            mrr_top1 = 0.0
            if gt_ids:
                top1_id = int(gt_ids[0])
                if top1_id in ranked:
                    top1_hit = 1.0
                    mrr_top1 = 1.0 / float(ranked.index(top1_id) + 1)
            top3_den = max(min(3, len(gt_ids)), 1)
            top3_set = {int(rid) for rid in gt_ids[:top3_den]}
            top3_cov = sum(1 for rid in ranked if rid in top3_set) / float(top3_den)
            return {
                "hits@10": int(hits),
                "recall@10": float(recall),
                "top1_hit": float(top1_hit),
                "mrr_top1": float(mrr_top1),
                "top3_coverage": float(top3_cov),
                "ndcg@10": ndcg_at_k(ranked, gt_ids, k=TOP_K),
                "returned_count": int(len(result_ids)),
                "gt_count": int(gt_count),
            }

        rtree_s, rtree_ids, rtree_meta = rtree_refine.execute(q["rect"], q["shape"], k=TOP_K)
        fused_s, fused_ids, fused_meta = fused_joint.execute(
            q["shape"],
            np.asarray(q["center"], dtype=np.float32),
            q["rect"],
            k=TOP_K,
        )
        static_loc_s, static_loc_ids, static_loc_meta = geo_system.static_location_first(q["shape"], q["rect"], return_meta=True)
        static_shape_s, static_shape_ids = geo_system.static_shape_first(q["shape"], q["rect"])
        adaptive_s, adaptive_ids, adaptive_route, adaptive_stats, adaptive_meta = geo_system.adaptive_optimizer(q["shape"], q["rect"], return_route=True)
        oracle_ids = static_loc_ids if static_loc_s <= static_shape_s else static_shape_ids
        oracle_latency_s = min(static_loc_s, static_shape_s)
        oracle_q_metrics = make_quality(list(oracle_ids))
        static_loc_ms = static_loc_s * 1000.0
        static_shape_ms = static_shape_s * 1000.0
        rtree_ms = rtree_s * 1000.0
        fused_ms = fused_s * 1000.0
        adaptive_ms = adaptive_s * 1000.0
        oracle_ms = oracle_latency_s * 1000.0
        regret_ms = oracle_regret_ms(adaptive_ms, static_loc_ms, static_shape_ms)
        oracle_route = "loc" if static_loc_ms <= static_shape_ms else "shape"
        bucket = manifest_row.get("bucket", q.get("bucket"))

        latencies["RTree-Refine"].append(rtree_ms)
        latencies["Fused-Joint"].append(fused_ms)
        latencies["Static-Loc"].append(static_loc_ms)
        latencies["Static-Shape"].append(static_shape_ms)
        latencies["Adaptive"].append(adaptive_ms)
        latencies["Oracle"].append(oracle_ms)
        regret_samples.append(regret_ms)
        route_counts["Adaptive"]["Shape" if adaptive_route == "shape" else "Loc"] += 1
        oracle_agreements.append(int(adaptive_route == oracle_route))
        detail_row = {
            "dataset": display_name,
            "query_idx": query_idx,
            "bucket": bucket,
            "radius": q["radius"],
            "rtree_refine_ms": rtree_ms,
            "fused_joint_ms": fused_ms,
            "static_loc_ms": static_loc_ms,
            "static_shape_ms": static_shape_ms,
            "adaptive_ms": adaptive_ms,
            "oracle_ms": oracle_ms,
            "oracle_route": oracle_route,
            "adaptive_regret_ms": regret_ms,
            "adaptive_pred_loc_ms": adaptive_meta["pred_location_ms"],
            "adaptive_pred_shape_ms": adaptive_meta["pred_shape_ms"],
            "adaptive_route": adaptive_route,
            "adaptive_expected_survivors": float(adaptive_stats["expected_survivors"]),
            "adaptive_k_prime": int(adaptive_stats["k_prime"]),
            "adaptive_head_guard_triggered": bool(adaptive_meta.get("head_guard_triggered", False)),
            "adaptive_bucket_ceiling_triggered": bool(adaptive_meta.get("bucket_ceiling_triggered", False)),
            "adaptive_fallback_triggered": bool(adaptive_meta.get("fallback_triggered", False)),
            "adaptive_filter_guard_triggered": bool(adaptive_meta.get("filter_guard_triggered", False)),
            "adaptive_filter_ceiling_triggered": bool(adaptive_meta.get("filter_ceiling_triggered", False)),
            "adaptive_shape_probe_count": int(adaptive_meta.get("shape_probe_count", 0)),
            "adaptive_shape_filtered_count": int(adaptive_meta.get("shape_filtered_count", 0)),
            "fused_joint_probe_budget": int(fused_meta.get("probe_budget", FUSED_JOINT_PROBE_BUDGET)),
            "fused_joint_prefilter_candidates": int(fused_meta.get("shape_probe_count", 0)),
            "fused_joint_postfilter_candidates": int(fused_meta.get("filtered_candidate_count", 0)),
            "rtree_refine_prefilter_candidates": int(rtree_meta.get("mbr_candidate_count", 0)),
            "rtree_refine_postfilter_candidates": int(rtree_meta.get("refined_candidate_count", 0)),
            "static_loc_prefilter_candidates": int(static_loc_meta.get("loc_prefilter_candidates", 0)),
            "static_loc_postfilter_candidates": int(static_loc_meta.get("loc_postfilter_candidates", 0)),
            "adaptive_final_plan": adaptive_meta.get("final_plan", adaptive_route),
            "adaptive_agrees_oracle": int(adaptive_route == oracle_route),
        }
        detail_rows.append(detail_row)
        bucket_groups.setdefault(str(bucket), []).append(detail_row)

        for strategy, latency_ms, result_ids in [
            ("RTree-Refine", rtree_ms, rtree_ids),
            ("Fused-Joint", fused_ms, fused_ids),
            ("Static-Loc", static_loc_ms, static_loc_ids),
            ("Static-Shape", static_shape_ms, static_shape_ids),
            ("AQO", adaptive_ms, adaptive_ids),
            ("Oracle", oracle_ms, oracle_ids),
        ]:
            q_metrics = make_quality(list(result_ids))
            if strategy == "Static-Loc":
                q_metrics["recall@10"] = 1.0
            elif strategy == "Oracle":
                q_metrics["recall@10"] = float(oracle_q_metrics["recall@10"])
            quality_rows_by_strategy[strategy].append(
                {
                    "dataset": display_name,
                    "strategy": strategy,
                    "query_idx": query_idx,
                    "bucket": bucket,
                    "latency_ms": latency_ms,
                    **q_metrics,
                }
            )

        route_start = time.perf_counter_ns()
        route_check, _stats_check, _meta_check = geo_system.choose_route(q["shape"], q["rect"], k=TOP_K, mode="cost")
        route_ns = time.perf_counter_ns() - route_start
        if route_check != adaptive_route:
            raise RuntimeError(f"Route mismatch on query {query_idx}: choose_route={route_check}, adaptive={adaptive_route}")
        aqo_metrics = make_quality(list(adaptive_ids))
        aqo_audit_rows.append(
            {
                "dataset": display_name,
                "query_idx": query_idx,
                "radius": float(q["radius"]),
                "radius_bucket": bucket,
                "adaptive_route": adaptive_route,
                "gt_count": int(gt_count),
                "returned_count": int(len(adaptive_ids)),
                "total_ms": float(adaptive_ms),
                "plan_ms": float(route_ns / 1e6),
                "plan_pct": float((route_ns / 1e6 / adaptive_ms) * 100.0) if adaptive_ms > 0 else float("nan"),
                **aqo_metrics,
                "pred_loc_ms": float(adaptive_meta["pred_location_ms"]),
                "pred_shape_ms": float(adaptive_meta["pred_shape_ms"]),
                "expected_survivors": float(adaptive_stats["expected_survivors"]),
                "k_prime": int(adaptive_stats["k_prime"]),
                "head_guard_triggered": bool(adaptive_meta.get("head_guard_triggered", False)),
                "bucket_ceiling_triggered": bool(adaptive_meta.get("bucket_ceiling_triggered", False)),
                "fallback_triggered": bool(adaptive_meta.get("fallback_triggered", False)),
                "filter_guard_triggered": bool(adaptive_meta.get("filter_guard_triggered", False)),
                "filter_ceiling_triggered": bool(adaptive_meta.get("filter_ceiling_triggered", False)),
                "shape_probe_count": int(adaptive_meta.get("shape_probe_count", 0)),
                "shape_filtered_count": int(adaptive_meta.get("shape_filtered_count", 0)),
                "final_plan": adaptive_meta.get("final_plan", adaptive_route),
            }
        )

    def summarize_route(name: str) -> dict:
        total = route_counts[name]["Loc"] + route_counts[name]["Shape"]
        return {
            "Loc": (route_counts[name]["Loc"] / total) * 100.0 if total else 0.0,
            "Shape": (route_counts[name]["Shape"] / total) * 100.0 if total else 0.0,
        }

    quality_detail_rows = [
        row
        for strategy_rows in quality_rows_by_strategy.values()
        for row in strategy_rows
    ]
    quality_summary_rows = [
        summarize_quality_strategy(display_name, strategy, rows)
        for strategy, rows in quality_rows_by_strategy.items()
    ]
    recall_by_strategy = {
        row["strategy"]: float(row["recall@10"])
        for row in quality_summary_rows
    }

    summary_rows = [
        summarize_strategy(display_name, "RTree-Refine", latencies["RTree-Refine"], recall_by_strategy["RTree-Refine"], None, None),
        summarize_strategy(display_name, "Fused-Joint", latencies["Fused-Joint"], recall_by_strategy["Fused-Joint"], None, None),
        summarize_strategy(display_name, "Static-Loc", latencies["Static-Loc"], recall_by_strategy["Static-Loc"], None, {"Loc": 100.0, "Shape": 0.0}),
        summarize_strategy(display_name, "Static-Shape", latencies["Static-Shape"], recall_by_strategy["Static-Shape"], None, {"Loc": 0.0, "Shape": 100.0}),
        summarize_strategy(
            display_name,
            "AQO",
            latencies["Adaptive"],
            recall_by_strategy["AQO"],
            float(np.mean(regret_samples)),
            summarize_route("Adaptive"),
            oracle_agreement_pct=100.0 * sum(oracle_agreements) / max(len(oracle_agreements), 1),
        ),
        summarize_strategy(display_name, "Oracle", latencies["Oracle"], recall_by_strategy["Oracle"], 0.0, None, None),
    ]
    audit_summary_rows = [summarize_aqo_audit(display_name, "ALL", aqo_audit_rows)]
    for bucket_name in sorted(bucket_groups.keys()):
        bucket_audit_rows = [row for row in aqo_audit_rows if row["radius_bucket"] == bucket_name]
        audit_summary_rows.append(summarize_aqo_audit(display_name, bucket_name, bucket_audit_rows))
    bucket_summary_rows = [
        summarize_bucket_rows(display_name, bucket_name, rows)
        for bucket_name, rows in sorted(bucket_groups.items())
    ]
    return summary_rows, detail_rows, quality_summary_rows, quality_detail_rows, audit_summary_rows, bucket_summary_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paper-aligned RQ1 end-to-end benchmark.")
    parser.add_argument("--datasets", nargs="+", default=["OSM-NY", "OSM-SG"])
    parser.add_argument("--limit", type=int, default=N_LIMIT)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--queries", type=int, default=NUM_QUERIES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--weights-path", type=str, default=None)
    parser.add_argument("--full-data-dir", type=str, default=None)
    parser.add_argument("--shape-data-dir", type=str, default=None)
    parser.add_argument("--shape-types", nargs="+", default=["polygon", "polyline"])
    parser.add_argument("--dataset-label", type=str, default=None)
    parser.add_argument("--workload-mode", choices=["uniform", "mixed_regime", "manifest"], default=DEFAULT_WORKLOAD_MODE)
    parser.add_argument("--bucket-specs-json", type=str, default=None)
    parser.add_argument("--workload-manifest", type=str, default=None)
    parser.add_argument("--save-workload-manifest", type=str, default=None)
    parser.add_argument("--uniform-radius-min", type=float, default=0.01)
    parser.add_argument("--uniform-radius-max", type=float, default=0.10)
    parser.add_argument("--include-oracle-agreement", action="store_true")
    parser.add_argument("--adaptive-cardinality-threshold", type=float, default=8000.0)
    parser.add_argument("--adaptive-tau-fraction", type=float, default=0.06)
    parser.add_argument("--adaptive-ratio-threshold", type=float, default=2.0)
    parser.add_argument("--adaptive-sigma-ratio", type=float, default=1.0)
    parser.add_argument("--adaptive-k-cap-multiplier", type=float, default=1000.0)
    parser.add_argument("--adaptive-cost-calibration-queries", type=int, default=128)
    parser.add_argument("--adaptive-cost-regularization", type=float, default=1e-3)
    parser.add_argument("--adaptive-cost-shape-penalty-ms", type=float, default=1.0)
    parser.add_argument("--adaptive-hbr-refine-margin-ms", type=float, default=0.1)
    parser.add_argument("--shape-search-ef-floor", type=int, default=200)
    parser.add_argument("--adaptive-head-guard-results", type=int, default=1)
    parser.add_argument(
        "--adaptive-shape-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--adaptive-shape-fallback-min-results", type=int, default=10)
    parser.add_argument("--adaptive-shape-filter-guard", type=int, default=0)
    parser.add_argument("--adaptive-shape-filtered-ceiling", type=int, default=0)
    parser.add_argument("--adaptive-hbr-bucket-ceiling", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "rq1_end_to_end_static",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_single_thread()
    set_seed(args.seed)
    summary_rows = []
    detail_rows = []
    quality_summary_rows = []
    quality_detail_rows = []
    audit_summary_rows = []
    bucket_summary_rows = []
    for dataset in args.datasets:
        ds_summary, ds_detail, ds_quality, ds_quality_detail, ds_audit, ds_bucket = evaluate_dataset(dataset, args)
        summary_rows.extend(ds_summary)
        detail_rows.extend(ds_detail)
        quality_summary_rows.extend(ds_quality)
        quality_detail_rows.extend(ds_quality_detail)
        audit_summary_rows.extend(ds_audit)
        bucket_summary_rows.extend(ds_bucket)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_json = args.output_dir / "rq1_end_to_end_static_summary.json"
    summary_csv = args.output_dir / "rq1_end_to_end_static_summary.csv"
    detail_csv = args.output_dir / "rq1_end_to_end_static_detail.csv"
    quality_csv = args.output_dir / "rq1_answer_quality_summary.csv"
    quality_json = args.output_dir / "rq1_answer_quality_summary.json"
    quality_detail_csv = args.output_dir / "rq1_answer_quality_detail.csv"
    quality_detail_json = args.output_dir / "rq1_answer_quality_detail.json"
    audit_csv = args.output_dir / "rq1_aqo_audit_summary.csv"
    audit_json = args.output_dir / "rq1_aqo_audit_summary.json"
    bucket_csv = args.output_dir / "rq1_bucket_summary.csv"
    bucket_json = args.output_dir / "rq1_bucket_summary.json"
    summary_json.write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    quality_json.write_text(json.dumps(quality_summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    quality_detail_json.write_text(json.dumps(quality_detail_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    audit_json.write_text(json.dumps(audit_summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    bucket_json.write_text(json.dumps(bucket_summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["dataset", "strategy", "median_ms", "mean_ms", "p95_ms", "recall@10", "regret_ms", "loc_pct", "shape_pct", "oracle_agreement_pct"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)
    with quality_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(quality_summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(quality_summary_rows)
    with quality_detail_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(quality_detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(quality_detail_rows)
    with audit_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(audit_summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(audit_summary_rows)
    with bucket_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(bucket_summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(bucket_summary_rows)
    with detail_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "query_idx",
                "bucket",
                "radius",
                "rtree_refine_ms",
                "fused_joint_ms",
                "static_loc_ms",
                "static_shape_ms",
                "adaptive_ms",
                "oracle_ms",
                "oracle_route",
                "adaptive_regret_ms",
                "adaptive_pred_loc_ms",
                "adaptive_pred_shape_ms",
                "adaptive_route",
                "adaptive_expected_survivors",
                "adaptive_k_prime",
                "adaptive_head_guard_triggered",
                "adaptive_bucket_ceiling_triggered",
                "adaptive_fallback_triggered",
                "adaptive_filter_guard_triggered",
                "adaptive_filter_ceiling_triggered",
                "adaptive_shape_probe_count",
                "adaptive_shape_filtered_count",
                "fused_joint_probe_budget",
                "fused_joint_prefilter_candidates",
                "fused_joint_postfilter_candidates",
                "rtree_refine_prefilter_candidates",
                "rtree_refine_postfilter_candidates",
                "static_loc_prefilter_candidates",
                "static_loc_postfilter_candidates",
                "adaptive_final_plan",
                "adaptive_agrees_oracle",
            ],
        )
        writer.writeheader()
        writer.writerows(detail_rows)

    print(f"{'Dataset':8s} {'Strategy':13s} {'Med.':>8} {'Mean':>8} {'P95':>8} {'Recall':>8} {'Regret':>9} {'Loc':>7} {'Shp':>7}")
    print("-" * 90)
    for row in summary_rows:
        loc = "---" if row["loc_pct"] is None else f"{row['loc_pct']:.1f}%"
        shp = "---" if row["shape_pct"] is None else f"{row['shape_pct']:.1f}%"
        regret = "---" if row["regret_ms"] is None else f"{row['regret_ms']:.2f}"
        recall = "---" if row["recall@10"] is None else f"{row['recall@10']:.3f}"
        print(
            f"{row['dataset']:8s} {row['strategy']:13s} "
            f"{row['median_ms']:8.2f} {row['mean_ms']:8.2f} {row['p95_ms']:8.2f} "
            f"{recall:>8} {regret:>9} {loc:>7} {shp:>7}"
        )
    print(f"Saved: {summary_json}")
    print(f"Saved: {summary_csv}")
    print(f"Saved: {quality_csv}")
    print(f"Saved: {quality_detail_csv}")
    print(f"Saved: {audit_csv}")
    print(f"Saved: {bucket_csv}")
    print(f"Saved: {detail_csv}")


if __name__ == "__main__":
    main()
