#!/usr/bin/env python3
"""Evaluate RQ2 robustness under CGE-style geometry corruption.

This is a test-time robustness protocol: the gallery remains clean while each
query is perturbed by the same topology-preserving corruptions used by CGE
training (vertex jitter, vertex split, and edge split). It complements the
Gaussian-noise and grid-snapping stress tests.
"""

import argparse
import json
import os
import sys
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
    jaccard_topk,
    load_polygon_items,
    load_state,
    normalize_family_name,
    retrieval_metrics,
    select_gallery_and_queries,
)
from utils.data_processing import GeometryProcessor  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights-root", type=str, required=True)
    p.add_argument("--datasets", type=str, default="OSM-NY,OSM-SG")
    p.add_argument("--ny-jsonl", type=str, default=str(ROOT / "data" / "newyork_nonpoint" / "test.jsonl"))
    p.add_argument("--sg-jsonl", type=str, default=str(ROOT / "data" / "singapore_nonpoint" / "test.jsonl"))
    p.add_argument("--families", type=str, default="dae,cl,poly2vec,gru,lstm")
    p.add_argument(
        "--corruption-mode",
        type=str,
        default="all",
        choices=["all", "jitter", "vertex_split", "edge_split"],
        help="Geometry corruption to apply: all=CGE composite, or a single primitive.",
    )
    p.add_argument("--corruption-scales", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--apply-prob", type=float, default=1.0)
    p.add_argument("--jitter-rel", type=float, default=0.005)
    p.add_argument("--vsplit-jitter-rel", type=float, default=0.01)
    p.add_argument("--esplit-jitter-rel", type=float, default=0.005)
    p.add_argument("--max-edge-splits", type=int, default=1)
    p.add_argument("--polyline-jitter-scale", type=float, default=1.0)
    p.add_argument("--polyline-disable-edge-split", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--no-canonicalization", action="store_true")
    p.add_argument("--polyline-no-canonicalization", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--gallery-size", type=int, default=100000)
    p.add_argument("--queries", type=int, default=500)
    p.add_argument("--eval-seed", type=int, default=42)
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--embed-batch-size", type=int, default=512)
    p.add_argument("--jaccard-k", type=int, default=10)
    p.add_argument("--num-runs", type=int, default=1)
    p.add_argument("--poly2vec-max-len", type=int, default=128)
    p.add_argument("--allow-missing-weights", action="store_true")
    p.add_argument("--out-dir", type=str, default=str(ROOT / "outputs" / "geometry_corruption_eval"))
    return p.parse_args()


def is_polyline_geom(geom_type: str) -> bool:
    return str(geom_type).lower() in {"polyline", "linestring", "multilinestring", "line"}


def corrupt_coords(
    coords: np.ndarray,
    geom_type: str,
    gp: GeometryProcessor,
    args,
    scale: float,
) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32)
    if coords.shape[0] <= 1:
        return coords
    if float(args.apply_prob) <= 0 or np.random.rand() >= float(args.apply_prob):
        return coords
    local_scale = float(scale)
    max_edge_splits = int(args.max_edge_splits)
    if is_polyline_geom(geom_type):
        local_scale *= float(args.polyline_jitter_scale)
        if args.polyline_disable_edge_split:
            max_edge_splits = 0
    mode = str(args.corruption_mode)
    if mode == "all":
        return gp.apply_composite_augmentations(
            coords,
            geom_type=geom_type,
            apply_prob=1.0,
            jitter_rel=float(args.jitter_rel) * local_scale,
            vsplit_jitter_rel=float(args.vsplit_jitter_rel) * local_scale,
            esplit_jitter_rel=float(args.esplit_jitter_rel) * local_scale,
            max_edge_splits=max_edge_splits,
        ).astype(np.float32)
    if mode == "jitter":
        return gp.augment_vertex_jitter(
            coords,
            sigma_rel=float(args.jitter_rel) * local_scale,
        ).astype(np.float32)
    if mode == "vertex_split":
        return gp.augment_vertex_split(
            coords,
            geom_type=geom_type,
            jitter_rel=float(args.vsplit_jitter_rel) * local_scale,
        ).astype(np.float32)
    if mode == "edge_split":
        if max_edge_splits <= 0:
            return coords
        return gp.augment_edge_split(
            coords,
            geom_type=geom_type,
            jitter_rel=float(args.esplit_jitter_rel) * local_scale,
            max_insertions=max_edge_splits,
        ).astype(np.float32)
    raise ValueError(f"Unknown corruption mode: {args.corruption_mode}")


def corrupt_items(items, gp: GeometryProcessor, args, scale: float, seed: int):
    state = np.random.get_state()
    np.random.seed(int(seed))
    try:
        out = []
        for it in items:
            coords = corrupt_coords(np.asarray(it["coords"], dtype=np.float32), it.get("type", "polygon"), gp, args, scale)
            out.append({"id": it["id"], "coords": coords.tolist(), "type": it.get("type", "polygon")})
        return out
    finally:
        np.random.set_state(state)


def scale_to_label(scale: float) -> str:
    return f"{float(scale):.3f}".rstrip("0").rstrip(".")


def weight_path_for(weights_root: str, ds_key: str, fam_raw: str, fam: str) -> Path:
    weight_dir = fam_raw
    root = Path(weights_root) / ds_key.lower().replace("-", "_") / weight_dir
    if fam == "poly2vec":
        return root / "model.pt"
    if fam in ("gru", "lstm"):
        return root / "final.pth"
    if fam == "dae":
        return root / "shape_autoencoder_best.pth"
    return root / "final_model.pth"


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gp = GeometryProcessor(img_size=int(args.img_size))

    family_specs = [(x.strip().lower(), normalize_family_name(x)) for x in args.families.split(",") if x.strip()]
    display_name = {
        "dae": "DAE",
        "vae": "VAE",
        "cl": "CL",
        "cl_novel": "CL_novel",
        "poly2vec": "Poly2Vec-Recon",
        "gru": "GRU",
        "lstm": "LSTM",
    }
    dataset_paths = {"OSM-NY": args.ny_jsonl, "OSM-SG": args.sg_jsonl}
    alias = {"NY": "OSM-NY", "OSM-NY": "OSM-NY", "SG": "OSM-SG", "OSM-SG": "OSM-SG"}
    selected = [alias[x.strip().upper()] for x in args.datasets.split(",") if x.strip()]

    rows = []
    for ds_key in selected:
        jsonl_path = dataset_paths[ds_key]
        if not jsonl_path or not os.path.isfile(jsonl_path):
            print(f"[SKIP] {ds_key}: no jsonl at {jsonl_path}")
            continue
        print(f"\n[{ds_key}] Loading {jsonl_path} ...")
        items = load_polygon_items(jsonl_path)
        print(f"  Loaded {len(items)} items")

        for run_idx in range(int(args.num_runs)):
            run_seed = int(args.eval_seed) + run_idx
            gal, qry = select_gallery_and_queries(items, int(args.gallery_size), int(args.queries), run_seed)
            gal_ids = [it["id"] for it in gal]
            qry_ids = [it["id"] for it in qry]
            print(f"  Run {run_idx}: gallery={len(gal)}, queries={len(qry)}")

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

                is_img = fam in ("dae", "vae", "cl")
                is_poly2vec = fam == "poly2vec"
                align_pca = fam == "dae" and not args.no_canonicalization

                if is_img:
                    gal_img = build_images_from_items(gal, gp, int(args.img_size), align_pca, args.polyline_no_canonicalization)
                    qry_img = build_images_from_items(qry, gp, int(args.img_size), align_pca, args.polyline_no_canonicalization)
                    Zdb = get_image_embeddings(model, fam, gal_img, int(args.embed_batch_size), device)
                    Zq_base = get_image_embeddings(model, fam, qry_img, int(args.embed_batch_size), device)
                elif is_poly2vec:
                    Zdb = get_poly2vec_embeddings(model, gal, device, int(args.poly2vec_max_len))
                    Zq_base = get_poly2vec_embeddings(model, qry, device, int(args.poly2vec_max_len))
                else:
                    gal_seq, gal_len = build_seqs_from_items(gal, gp, int(args.seq_len), align_pca=False, polyline_no_canonicalization=args.polyline_no_canonicalization)
                    qry_seq, qry_len = build_seqs_from_items(qry, gp, int(args.seq_len), align_pca=False, polyline_no_canonicalization=args.polyline_no_canonicalization)
                    Zdb = get_seq_embeddings(model, gal_seq, gal_len, int(args.embed_batch_size), device)
                    Zq_base = get_seq_embeddings(model, qry_seq, qry_len, int(args.embed_batch_size), device)

                for scale in args.corruption_scales:
                    qry_corr = corrupt_items(qry, gp, args, float(scale), seed=run_seed + int(round(float(scale) * 10000)))
                    if is_img:
                        q_img_corr = build_images_from_items(qry_corr, gp, int(args.img_size), align_pca, args.polyline_no_canonicalization)
                        Zq_corr = get_image_embeddings(model, fam, q_img_corr, int(args.embed_batch_size), device)
                    elif is_poly2vec:
                        Zq_corr = get_poly2vec_embeddings(model, qry_corr, device, int(args.poly2vec_max_len))
                    else:
                        q_seq_corr, q_len_corr = build_seqs_from_items(qry_corr, gp, int(args.seq_len), align_pca=False, polyline_no_canonicalization=args.polyline_no_canonicalization)
                        Zq_corr = get_seq_embeddings(model, q_seq_corr, q_len_corr, int(args.embed_batch_size), device)

                    ev = retrieval_metrics(Zq_corr, Zdb, qry_ids, gal_ids)
                    j10 = jaccard_topk(Zq_base, Zq_corr, Zdb, int(args.jaccard_k))
                    rows.append({
                        "dataset": ds_key,
                        "run": run_idx,
                        "model": display_name[fam_raw],
                        "mode": str(args.corruption_mode),
                        "scale": float(scale),
                        "recall@1": ev["recall@1"],
                        "mrr": ev["mrr"],
                        "mean_rank": ev["mean_rank"],
                        "jaccard@10": j10,
                    })

    df = pd.DataFrame(rows)
    detail_path = out_dir / "corruption_detail.csv"
    df.to_csv(detail_path, index=False)

    summary = df.groupby(["dataset", "model", "mode", "scale"]).agg(
        r1_mean=("recall@1", "mean"),
        r1_std=("recall@1", "std"),
        mrr_mean=("mrr", "mean"),
        mrr_std=("mrr", "std"),
        mr_mean=("mean_rank", "mean"),
        mr_std=("mean_rank", "std"),
        j10_mean=("jaccard@10", "mean"),
        j10_std=("jaccard@10", "std"),
    ).reset_index()
    summary_path = out_dir / "corruption_summary.csv"
    summary.to_csv(summary_path, index=False)

    meta = {
        "apply_prob": float(args.apply_prob),
        "corruption_mode": str(args.corruption_mode),
        "jitter_rel": float(args.jitter_rel),
        "vsplit_jitter_rel": float(args.vsplit_jitter_rel),
        "esplit_jitter_rel": float(args.esplit_jitter_rel),
        "max_edge_splits": int(args.max_edge_splits),
        "polyline_jitter_scale": float(args.polyline_jitter_scale),
        "polyline_disable_edge_split": bool(args.polyline_disable_edge_split),
        "corruption_scales": [float(x) for x in args.corruption_scales],
    }
    (out_dir / "corruption_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\nSaved: {detail_path}")
    print(f"Saved: {summary_path}")
    print("\n" + "=" * 82)
    print("GEOMETRY CORRUPTION ROBUSTNESS SUMMARY")
    print("=" * 82)
    print(f"{'Dataset':8s} {'Model':16s} {'Mode':12s} {'Scale':>6s} | {'R@1':>7s}  {'MRR':>7s}  {'J@10':>7s}")
    print("-" * 82)
    for _, row in summary.sort_values(["dataset", "model", "mode", "scale"]).iterrows():
        print(
            f"{row['dataset']:8s} {row['model']:16s} {row['mode']:12s} {scale_to_label(row['scale']):>6s} | "
            f"{row['r1_mean']:7.4f}  {row['mrr_mean']:7.4f}  {row['j10_mean']:7.4f}"
        )
    print("=" * 82)


if __name__ == "__main__":
    main()
