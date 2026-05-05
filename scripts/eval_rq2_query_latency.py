#!/usr/bin/env python3
"""Measure CPU query latency for the RQ2 shape-retrieval path.

This script measures per-query latency on the shape retrieval path only:
  preprocess -> encode -> exact top-k search over a fixed clean gallery.

It is intentionally separate from RQ2/RQ3 system-level latency because it does
not include any location index or optimizer logic.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(Path(__file__).resolve().parent))

from eval_noise_pretrained import (  # noqa: E402
    build_images_from_items,
    build_model,
    build_poly2vec_model,
    build_seqs_from_items,
    get_image_embeddings,
    get_poly2vec_embeddings,
    get_seq_embeddings,
    load_polygon_items,
    load_state,
    normalize_family_name,
    select_gallery_and_queries,
)
from utils.data_processing import GeometryProcessor  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="RQ2 query latency on CPU shape retrieval path.")
    p.add_argument("--weights-root", type=str, required=True)
    p.add_argument("--datasets", type=str, default="OSM-SG,OSM-NY")
    p.add_argument("--ny-jsonl", type=str, default=str(ROOT / "data" / "newyork_nonpoint" / "test.jsonl"))
    p.add_argument("--sg-jsonl", type=str, default=str(ROOT / "data" / "singapore_nonpoint" / "test.jsonl"))
    p.add_argument("--families", type=str, default="dae,cl,poly2vec,gru,lstm")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--cpu-threads", type=int, default=1)
    p.add_argument("--gallery-size", type=int, default=100000)
    p.add_argument("--queries", type=int, default=500)
    p.add_argument("--eval-seed", type=int, default=42)
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--embed-batch-size", type=int, default=512)
    p.add_argument("--poly2vec-max-len", type=int, default=128)
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--warmup-queries", type=int, default=20)
    p.add_argument("--no-canonicalization", action="store_true")
    p.add_argument("--polyline-no-canonicalization", action="store_true")
    p.add_argument("--allow-missing-weights", action="store_true")
    p.add_argument("--out-dir", type=str, default=str(ROOT / "outputs" / "rq2_query_latency"))
    return p.parse_args()


def weight_path_for(weights_root: str, ds_key: str, fam_raw: str, fam: str) -> Path:
    root = Path(weights_root) / ds_key.lower().replace("-", "_") / fam_raw
    if fam == "poly2vec":
        return root / "model.pt"
    if fam in ("gru", "lstm"):
        return root / "final.pth"
    if fam == "dae":
        return root / "shape_autoencoder_best.pth"
    return root / "final_model.pth"


def summarize_ms(values_ns: list[int]) -> dict[str, float]:
    arr = np.asarray(values_ns, dtype=np.float64) / 1e6
    if arr.size == 0:
        return {
            "mean_ms": float("nan"),
            "median_ms": float("nan"),
            "p95_ms": float("nan"),
        }
    return {
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def exact_topk_search(scores: np.ndarray, k: int) -> np.ndarray:
    k = int(min(max(k, 1), scores.shape[0]))
    idx = np.argpartition(scores, -k)[-k:]
    idx = idx[np.argsort(scores[idx])[::-1]]
    return idx


def main():
    args = parse_args()
    torch.set_num_threads(max(int(args.cpu_threads), 1))
    if hasattr(torch, "set_num_interop_threads"):
        try:
            torch.set_num_interop_threads(max(int(args.cpu_threads), 1))
        except RuntimeError:
            pass

    device = torch.device(args.device)
    if device.type != "cpu":
        raise ValueError("RQ2 query latency should be measured on CPU; pass --device cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gp = GeometryProcessor(img_size=int(args.img_size))

    family_specs = [(x.strip().lower(), normalize_family_name(x)) for x in args.families.split(",") if x.strip()]
    display_name = {
        "dae": "DAE",
        "vae": "VAE",
        "cl": "CL",
        "cl_novel": "CL_novel",
        "poly2vec": "Poly2Vec",
        "gru": "GRU",
        "lstm": "LSTM",
    }
    dataset_paths = {"OSM-NY": args.ny_jsonl, "OSM-SG": args.sg_jsonl}
    alias = {"NY": "OSM-NY", "OSM-NY": "OSM-NY", "SG": "OSM-SG", "OSM-SG": "OSM-SG"}
    selected = [alias[x.strip().upper()] for x in args.datasets.split(",") if x.strip()]

    per_query_rows = []
    summary_rows = []

    for ds_key in selected:
        jsonl_path = dataset_paths[ds_key]
        if not jsonl_path or not os.path.isfile(jsonl_path):
            print(f"[SKIP] {ds_key}: no jsonl at {jsonl_path}")
            continue
        print(f"\n[{ds_key}] Loading {jsonl_path} ...")
        items = load_polygon_items(jsonl_path)
        print(f"  Loaded {len(items)} items")
        gal, qry = select_gallery_and_queries(items, int(args.gallery_size), int(args.queries), int(args.eval_seed))
        print(f"  gallery={len(gal)}, queries={len(qry)}")

        for fam_raw, fam in family_specs:
            weight_file = weight_path_for(args.weights_root, ds_key, fam_raw, fam)
            if not weight_file.exists():
                if args.allow_missing_weights:
                    print(f"  [SKIP] {fam_raw}: no weight at {weight_file}")
                    continue
                raise FileNotFoundError(f"{ds_key} missing requested weight for {fam_raw}: {weight_file}")

            print(f"  Loading {fam_raw} from {weight_file} ...")
            if fam == "poly2vec":
                model = build_poly2vec_model(str(weight_file), device)
            else:
                model = build_model(fam, device, str(weight_file))
                model = load_state(model, str(weight_file), device).to(device)
                model.eval()

            is_img = fam in ("dae", "vae", "cl")
            is_poly2vec = fam == "poly2vec"
            align_pca = fam == "dae" and not args.no_canonicalization

            t0 = time.perf_counter_ns()
            if is_img:
                gal_img = build_images_from_items(gal, gp, int(args.img_size), align_pca, args.polyline_no_canonicalization)
                Zdb = get_image_embeddings(model, fam, gal_img, int(args.embed_batch_size), device)
            elif is_poly2vec:
                Zdb = get_poly2vec_embeddings(model, gal, device, int(args.poly2vec_max_len))
            else:
                gal_seq, gal_len = build_seqs_from_items(
                    gal,
                    gp,
                    int(args.seq_len),
                    align_pca=False,
                    polyline_no_canonicalization=args.polyline_no_canonicalization,
                )
                Zdb = get_seq_embeddings(model, gal_seq, gal_len, int(args.embed_batch_size), device)
            gallery_build_ns = time.perf_counter_ns() - t0

            preprocess_ns_all: list[int] = []
            encode_ns_all: list[int] = []
            search_ns_all: list[int] = []
            total_ns_all: list[int] = []

            warmup = min(int(args.warmup_queries), len(qry))
            for idx in range(warmup):
                it = qry[idx]
                if is_img:
                    arr = build_images_from_items([it], gp, int(args.img_size), align_pca, args.polyline_no_canonicalization)
                    _ = get_image_embeddings(model, fam, arr, 1, device)
                elif is_poly2vec:
                    _ = get_poly2vec_embeddings(model, [it], device, int(args.poly2vec_max_len))
                else:
                    seq, ln = build_seqs_from_items([it], gp, int(args.seq_len), align_pca=False, polyline_no_canonicalization=args.polyline_no_canonicalization)
                    _ = get_seq_embeddings(model, seq, ln, 1, device)

            for round_idx in range(int(args.rounds)):
                for q_idx, it in enumerate(qry):
                    total_start = time.perf_counter_ns()

                    prep_start = total_start
                    if is_img:
                        q_input = build_images_from_items([it], gp, int(args.img_size), align_pca, args.polyline_no_canonicalization)
                    elif is_poly2vec:
                        q_input = [it]
                    else:
                        q_input = build_seqs_from_items(
                            [it],
                            gp,
                            int(args.seq_len),
                            align_pca=False,
                            polyline_no_canonicalization=args.polyline_no_canonicalization,
                        )
                    prep_ns = time.perf_counter_ns() - prep_start

                    enc_start = time.perf_counter_ns()
                    if is_img:
                        zq = get_image_embeddings(model, fam, q_input, 1, device)[0]
                    elif is_poly2vec:
                        zq = get_poly2vec_embeddings(model, q_input, device, int(args.poly2vec_max_len))[0]
                    else:
                        q_seq, q_len = q_input
                        zq = get_seq_embeddings(model, q_seq, q_len, 1, device)[0]
                    enc_ns = time.perf_counter_ns() - enc_start

                    search_start = time.perf_counter_ns()
                    scores = Zdb @ zq
                    _ = exact_topk_search(scores, int(args.topk))
                    search_ns = time.perf_counter_ns() - search_start

                    total_ns = time.perf_counter_ns() - total_start

                    preprocess_ns_all.append(prep_ns)
                    encode_ns_all.append(enc_ns)
                    search_ns_all.append(search_ns)
                    total_ns_all.append(total_ns)
                    per_query_rows.append(
                        {
                            "dataset": ds_key,
                            "model": display_name[fam_raw],
                            "round": round_idx,
                            "query_idx": q_idx,
                            "gallery_size": len(gal),
                            "topk": int(args.topk),
                            "preprocess_ms": prep_ns / 1e6,
                            "encode_ms": enc_ns / 1e6,
                            "search_ms": search_ns / 1e6,
                            "total_ms": total_ns / 1e6,
                        }
                    )

            prep_stats = summarize_ms(preprocess_ns_all)
            enc_stats = summarize_ms(encode_ns_all)
            search_stats = summarize_ms(search_ns_all)
            total_stats = summarize_ms(total_ns_all)
            summary_rows.append(
                {
                    "dataset": ds_key,
                    "model": display_name[fam_raw],
                    "gallery_size": len(gal),
                    "queries": len(qry),
                    "rounds": int(args.rounds),
                    "cpu_threads": int(args.cpu_threads),
                    "topk": int(args.topk),
                    "gallery_build_s": gallery_build_ns / 1e9,
                    "preprocess_mean_ms": prep_stats["mean_ms"],
                    "preprocess_median_ms": prep_stats["median_ms"],
                    "preprocess_p95_ms": prep_stats["p95_ms"],
                    "encode_mean_ms": enc_stats["mean_ms"],
                    "encode_median_ms": enc_stats["median_ms"],
                    "encode_p95_ms": enc_stats["p95_ms"],
                    "search_mean_ms": search_stats["mean_ms"],
                    "search_median_ms": search_stats["median_ms"],
                    "search_p95_ms": search_stats["p95_ms"],
                    "total_mean_ms": total_stats["mean_ms"],
                    "total_median_ms": total_stats["median_ms"],
                    "total_p95_ms": total_stats["p95_ms"],
                }
            )

    detail_df = pd.DataFrame(per_query_rows)
    summary_df = pd.DataFrame(summary_rows)

    detail_path = out_dir / "rq2_query_latency_detail.csv"
    summary_path = out_dir / "rq2_query_latency_summary.csv"
    detail_df.to_csv(detail_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print(f"\nSaved: {detail_path}")
    print(f"Saved: {summary_path}")
    if not summary_df.empty:
        print("\n" + "=" * 104)
        print("RQ2 QUERY LATENCY SUMMARY (CPU)")
        print("=" * 104)
        print(
            f"{'Dataset':8s} {'Model':10s} | {'Prep(ms)':>10s} {'Encode(ms)':>10s} {'Search(ms)':>10s} {'Total(ms)':>10s}"
        )
        print("-" * 104)
        for _, row in summary_df.sort_values(["dataset", "model"]).iterrows():
            print(
                f"{row['dataset']:8s} {row['model']:10s} | "
                f"{row['preprocess_median_ms']:10.3f} {row['encode_median_ms']:10.3f} "
                f"{row['search_median_ms']:10.3f} {row['total_median_ms']:10.3f}"
            )
        print("=" * 104)


if __name__ == "__main__":
    main()
