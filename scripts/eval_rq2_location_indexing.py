#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from utils.rq2_benchmark import (  # noqa: E402
    PAPER_RQ2_MODELS,
    benchmark_location_model,
    build_paper_rq2_model,
    format_results_table,
    load_rq2_dataset,
    sample_real_queries,
    set_global_seed,
    write_results_csv,
    write_results_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paper-aligned RQ2 benchmark for location indexing baselines."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["OSM-NY", "OSM-SG"],
        help="Dataset aliases or concrete directory paths; defaults to OSM-NY and OSM-SG.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "data",
        help="Repository data root; used when --datasets contains aliases.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Splits used for indexing and evaluation; RQ2 defaults to the full object corpus.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(PAPER_RQ2_MODELS),
        help="Baselines to run; defaults to all models in the main paper table.",
    )
    parser.add_argument(
        "--latency-queries",
        type=int,
        default=100000,
        help="Number of lookup-latency queries sampled from real object centroids.",
    )
    parser.add_argument(
        "--latency-rounds",
        type=int,
        default=5,
        help="Number of lookup-latency measurement rounds; defaults to the median of 5 rounds.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional real-data truncation for local smoke runs; do not pass for paper results.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for real-object sampling.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for torch baselines; CPU is recommended for comparable build-time results.",
    )
    parser.add_argument(
        "--show-progress",
        action="store_true",
        help="Show training progress for MLP-style baselines.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "rq2_location_indexing",
        help="Result output directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    set_global_seed(args.seed)

    rows = []
    for dataset in args.datasets:
        display_name, data_dir, coords, ids = load_rq2_dataset(
            dataset=dataset,
            data_root=args.data_root,
            splits=args.splits,
            max_samples=args.max_samples,
            seed=args.seed,
        )
        logging.info("RQ2 dataset=%s data_dir=%s N=%d", display_name, data_dir, len(coords))
        query_coords = sample_real_queries(coords, num_queries=args.latency_queries, seed=args.seed)

        for model_name in args.models:
            logging.info("Running %s on %s", model_name, display_name)
            model = build_paper_rq2_model(
                model_name,
                device=args.device,
                show_progress=args.show_progress,
            )
            result = benchmark_location_model(
                model_name=model_name,
                model=model,
                coords=coords,
                ids=ids,
                latency_queries=query_coords,
                latency_rounds=args.latency_rounds,
            )
            result.dataset = display_name
            rows.append(result)
            args.output_dir.mkdir(parents=True, exist_ok=True)
            write_results_json(args.output_dir / "rq2_location_indexing.json", rows)
            write_results_csv(args.output_dir / "rq2_location_indexing.csv", rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_results_json(args.output_dir / "rq2_location_indexing.json", rows)
    write_results_csv(args.output_dir / "rq2_location_indexing.csv", rows)
    print(format_results_table(rows))


if __name__ == "__main__":
    main()
