#!/usr/bin/env python3
"""
eval_noise_pretrained.py

Run noise-robustness evaluation with pretrained model weights.
Supports image models (DAE/VAE/CL) and sequence models (GRU/LSTM).

Example:
  python scripts/eval_noise_pretrained.py \
    --weights-root outputs/rq1_final_nonpoint \
    --ny-jsonl data/newyork_nonpoint/test.jsonl \
    --sg-jsonl data/singapore_nonpoint/test.jsonl \
    --sigmas 0.001 0.005 0.01 0.02 0.05 0.1 0.2 \
    --device cpu \
    --gallery-size 100000 \
    --queries 500 \
    --eval-seed 42
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from utils.data_processing import GeometryProcessor
from utils.poly2vec_baseline import (
    build_poly2vec_encoder,
    coords_and_types_from_items,
    encode_mixed_poly2vec,
    infer_poly2vec_out_dim,
    load_poly2vec_state_dict,
    poly2vec_is_available,
)
from utils.rq1_model_utils import (
    infer_cl_proj_dim as infer_cl_proj_dim_from_ckpt,
    infer_seq_model_config as infer_seq_model_config_from_ckpt,
    infer_shape_latent_dim as infer_shape_latent_dim_from_ckpt,
    unwrap_model_state,
)
from model.shape_autoencoder import LightShapeAutoencoder64, LightShapeVAE64, ContrastiveShapeEncoder64
from model.shape_point_autoencoder import SeqGRUPointAE, SeqLSTMPointAE

_P2V_AVAILABLE, _P2V_ERROR = poly2vec_is_available()


# ----------------------------------------------------------------------
# Noise / geometry utilities (mirrored from train_shape_autoencoder.py)
# ----------------------------------------------------------------------

def distort_coords(coords: np.ndarray, sigma: float, rng: np.random.RandomState) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32)
    if coords.size == 0:
        return coords
    noise = rng.normal(0.0, sigma, size=coords.shape).astype(np.float32)
    return coords + noise


def canonicalize_coords(coords: np.ndarray, gp: GeometryProcessor, align_pca: bool) -> np.ndarray:
    y = coords.astype(np.float32)
    if align_pca:
        y = gp.pca_align_only(y)
    else:
        y = y - np.mean(y, axis=0, keepdims=True)
    y = gp.normalize_to_unit_range(y.astype(np.float32))
    return y.astype(np.float32)


def resolve_align_pca(align_pca: bool, geom_type: str, polyline_no_canonicalization: bool) -> bool:
    if not align_pca:
        return False
    if polyline_no_canonicalization and str(geom_type).lower() in {"polyline", "linestring", "multilinestring", "line"}:
        return False
    return True


def build_images_from_items(items, gp: GeometryProcessor, img_size: int, align_pca: bool, polyline_no_canonicalization: bool = False) -> np.ndarray:
    arr = []
    for it in items:
        c = np.asarray(it["coords"], dtype=np.float32)
        geom_type = it.get("type", "polygon")
        cc = canonicalize_coords(c, gp, resolve_align_pca(align_pca, geom_type, polyline_no_canonicalization))
        render_type = "polygon" if geom_type == "polygon" else "polyline"
        img = gp.render_geometry_single_channel(cc, render_type).astype(np.float32) / 255.0
        arr.append(img[None])
    if not arr:
        return np.zeros((0, 1, img_size, img_size), dtype=np.float32)
    return np.stack(arr, axis=0).astype(np.float32)


def maybe_close_ring(coords: np.ndarray, geom_type: str) -> np.ndarray:
    pts = np.asarray(coords, dtype=np.float32)
    if str(geom_type) == "polygon" and pts.shape[0] >= 2:
        if np.linalg.norm(pts[0] - pts[-1]) > 1e-6:
            pts = np.concatenate([pts, pts[:1]], axis=0)
    return pts.astype(np.float32)


def build_seqs_from_items(items, gp: GeometryProcessor, seq_len: int, align_pca: bool = True, polyline_no_canonicalization: bool = False) -> tuple:
    seqs, lens = [], []
    for it in items:
        c = np.asarray(it["coords"], dtype=np.float32)
        c = maybe_close_ring(c, it.get("type", "polygon"))
        c = canonicalize_coords(
            c,
            gp,
            resolve_align_pca(align_pca, it.get("type", "polygon"), polyline_no_canonicalization),
        )
        s, l = resample_polyline(c, seq_len)
        seqs.append(s)
        lens.append(l)
    if not seqs:
        return np.zeros((0, seq_len, 2), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.stack(seqs, axis=0), np.asarray(lens, dtype=np.int64)


def resample_polyline(coords: np.ndarray, seq_len: int):
    x = np.asarray(coords, dtype=np.float32)
    n = x.shape[0]
    if n <= 1:
        return np.zeros((seq_len, 2), dtype=np.float32), 0
    diffs = x[1:] - x[:-1]
    seg = np.linalg.norm(diffs, axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    total = float(s[-1])
    if total <= 1e-8:
        out = np.zeros((seq_len, 2), dtype=np.float32)
        out[: min(n, seq_len)] = x[: min(n, seq_len)]
        return out, min(n, seq_len)
    t = np.linspace(0.0, total, num=seq_len, dtype=np.float32)
    idx = np.searchsorted(s, t, side="right") - 1
    idx = np.clip(idx, 0, n - 2)
    t0, t1 = s[idx], s[idx + 1]
    alpha = (t - t0) / np.maximum(t1 - t0, 1e-8)
    out = x[idx] + (x[idx + 1] - x[idx]) * alpha[:, None]
    return out.astype(np.float32), seq_len


def row_normalize(z: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(z, axis=1, keepdims=True)
    n = np.maximum(n, 1e-9)
    return z / n


def load_state(model, path: str, device: torch.device):
    state = unwrap_model_state(torch.load(path, map_location=device))
    model.load_state_dict(state, strict=False)
    return model


def infer_shape_latent_dim(path: str, device: torch.device, default: int = 64) -> int:
    return infer_shape_latent_dim_from_ckpt(path, device, default=default)


def infer_cl_proj_dim(path: str, device: torch.device, default: int = 64) -> int:
    return infer_cl_proj_dim_from_ckpt(path, device, default=default)


def infer_seq_model_config(path: str, device: torch.device, default_hidden: int = 128, default_latent: int = 64, default_num_layers: int = 1):
    return infer_seq_model_config_from_ckpt(
        path,
        device,
        default_hidden=default_hidden,
        default_latent=default_latent,
        default_num_layers=default_num_layers,
    )


def build_poly2vec_model(path: str, device: torch.device):
    if not _P2V_AVAILABLE:
        raise RuntimeError(f"poly2vec-main unavailable: {_P2V_ERROR}")
    state = torch.load(path, map_location=device)
    d_out = infer_poly2vec_out_dim(state, default=64)
    model, _ = build_poly2vec_encoder(device=device, d_out=d_out)
    model.load_state_dict(load_poly2vec_state_dict(state), strict=False)
    return model.to(device)


def get_image_embeddings(model, family: str, images_np: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    if images_np.size == 0:
        return np.zeros((0, 1), dtype=np.float32)
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, images_np.shape[0], batch_size):
            xb = torch.from_numpy(images_np[i:i + batch_size]).to(device)
            zb = model.encode(xb)
            if isinstance(zb, tuple):
                zb = zb[0]
            outs.append(zb.cpu().numpy())
    z = np.concatenate(outs, axis=0)
    return row_normalize(z.astype(np.float32))


def get_seq_embeddings(model, seq_np: np.ndarray, len_np: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    if seq_np.size == 0:
        return np.zeros((0, 1), dtype=np.float32)
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, seq_np.shape[0], batch_size):
            xb = torch.from_numpy(seq_np[i:i + batch_size]).to(device)
            lb = torch.from_numpy(len_np[i:i + batch_size]).to(device)
            zb = model.encode(xb, lb).cpu().numpy()
            outs.append(zb)
    z = np.concatenate(outs, axis=0)
    return row_normalize(z.astype(np.float32))


def get_poly2vec_embeddings(model, items, device: torch.device, max_len: int) -> np.ndarray:
    coords_list, geom_types = coords_and_types_from_items(items)
    if not coords_list:
        d_out = int(getattr(getattr(model, "args", None), "d_out", 64))
        return np.zeros((0, d_out), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        z = encode_mixed_poly2vec(
            model,
            coords_list,
            geom_types,
            device=device,
            max_len=max_len,
        )
    return row_normalize(z.cpu().numpy().astype(np.float32))


def retrieval_metrics(Zq: np.ndarray, Zdb: np.ndarray, q_ids, gal_ids) -> dict:
    if Zq.size == 0 or Zdb.size == 0:
        return {"recall@1": float("nan"), "mrr": float("nan"), "mean_rank": float("nan")}
    sims = Zdb @ Zq.T
    Q = sims.shape[1]
    gal_pos = {gid: i for i, gid in enumerate(gal_ids)}
    ranks, rr, r1 = [], [], 0
    for qi in range(Q):
        gid = q_ids[qi]
        gt = gal_pos.get(gid, None)
        if gt is None:
            continue
        s = sims[:, qi]
        order = np.argsort(s)[::-1]
        pos = int(np.where(order == gt)[0][0])
        ranks.append(pos + 1)
        rr.append(1.0 / float(pos + 1))
        if pos == 0:
            r1 += 1
    n = max(len(ranks), 1)
    return {
        "recall@1": float(r1) / n,
        "mrr": float(np.mean(rr)) if rr else 0.0,
        "mean_rank": float(np.mean(ranks)) if ranks else 0.0,
    }


def jaccard_topk(Zq_a: np.ndarray, Zq_b: np.ndarray, Zdb: np.ndarray, k: int) -> float:
    if Zq_a.size == 0 or Zq_b.size == 0 or Zdb.size == 0:
        return float("nan")
    sims_a = Zdb @ Zq_a.T
    sims_b = Zdb @ Zq_b.T
    G = sims_a.shape[0]
    Q = sims_a.shape[1]
    k = min(k, G)
    jac = []
    for qi in range(Q):
        oa = np.argsort(sims_a[:, qi])[::-1][:k]
        ob = np.argsort(sims_b[:, qi])[::-1][:k]
        inter = len(set(oa.tolist()) & set(ob.tolist()))
        uni = len(set(oa.tolist()) | set(ob.tolist()))
        jac.append(float(inter) / float(max(uni, 1)))
    return float(np.mean(jac)) if jac else float("nan")


# ----------------------------------------------------------------------
# Dataset loading
# ----------------------------------------------------------------------

def load_polygon_items(jsonl_path: str, max_items: int = 0):
    items = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("type") == "point":
                continue
            raw = obj.get("coords", obj.get("padded_coordinates", []))
            pts = np.asarray(raw, dtype=np.float32)
            if pts.ndim != 2 or pts.shape[0] < 2:
                continue
            items.append({"id": str(obj.get("id", len(items))), "coords": pts.tolist(), "type": obj.get("type", "polygon")})
            if max_items > 0 and len(items) >= max_items:
                break
    return items


def select_gallery_and_queries(items, gal_size, q_size, seed):
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(items), size=min(gal_size, len(items)), replace=False)
    gal = [items[i] for i in idx]
    q_idx = rng.choice(len(gal), size=min(q_size, len(gal)), replace=False)
    qry = [gal[i] for i in q_idx]
    return gal, qry


# ----------------------------------------------------------------------
# Model construction
# ----------------------------------------------------------------------

def build_model(family: str, device: torch.device, weight_path: Optional[str] = None):
    latent_dim = infer_shape_latent_dim(weight_path, device) if weight_path and family in ("dae", "vae", "cl") else 64
    if family == "dae":
        return LightShapeAutoencoder64(latent_dim=latent_dim, base_channels=32)
    elif family == "vae":
        return LightShapeVAE64(latent_dim=latent_dim, base_channels=32)
    elif family == "cl":
        proj_dim = infer_cl_proj_dim(weight_path, device) if weight_path else 64
        return ContrastiveShapeEncoder64(latent_dim=latent_dim, proj_dim=proj_dim, base_channels=32)
    elif family == "gru":
        hidden_dim, latent_dim, num_layers = infer_seq_model_config(weight_path, device) if weight_path else (128, 64, 1)
        return SeqGRUPointAE(input_dim=2, hidden_dim=hidden_dim, latent_dim=latent_dim, num_layers=num_layers)
    elif family == "lstm":
        hidden_dim, latent_dim, num_layers = infer_seq_model_config(weight_path, device) if weight_path else (128, 64, 1)
        return SeqLSTMPointAE(input_dim=2, hidden_dim=hidden_dim, latent_dim=latent_dim, num_layers=num_layers)
    raise ValueError(f"Unknown family: {family}")


def normalize_family_name(family: str) -> str:
    fam = str(family).strip().lower()
    if fam == "cl_novel":
        return "cl"
    return fam


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights-root", type=str, required=True,
                   help="Root containing osm_ny/ and osm_sg/ subdirs with model weights")
    p.add_argument("--datasets", type=str, default="OSM-NY,OSM-SG",
                   help="Comma-separated datasets to evaluate, e.g. OSM-SG or OSM-NY,OSM-SG")
    p.add_argument("--ny-jsonl", type=str, default=str(ROOT / "data" / "newyork_nonpoint" / "test.jsonl"))
    p.add_argument("--sg-jsonl", type=str, default=str(ROOT / "data" / "singapore_nonpoint" / "test.jsonl"))
    p.add_argument("--sigmas", type=float, nargs="+",
                   default=[0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--gallery-size", type=int, default=100000)
    p.add_argument("--queries", type=int, default=500)
    p.add_argument("--eval-seed", type=int, default=42)
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--embed-batch-size", type=int, default=512)
    p.add_argument("--jaccard-k", type=int, default=10)
    p.add_argument("--num-runs", type=int, default=1)
    p.add_argument("--poly2vec-max-len", type=int, default=128)
    p.add_argument("--no-canonicalization", action="store_true",
                   help="Disable PCA canonicalization for DAE/CGE to match the No-Canon protocol.")
    p.add_argument("--polyline-no-canonicalization", action="store_true")
    p.add_argument("--families", type=str, default="dae,vae,cl,poly2vec,gru,lstm")
    p.add_argument("--allow-missing-weights", action="store_true")
    p.add_argument("--out-dir", type=str, default=str(ROOT / "outputs/noise_robustness_eval"))
    return p.parse_args()


def sigma_to_key(s):
    s = float(s)
    key = f"{s:.3f}".rstrip("0").rstrip(".")
    return key


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gp = GeometryProcessor(img_size=args.img_size)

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
    available_datasets = {"OSM-NY": args.ny_jsonl, "OSM-SG": args.sg_jsonl}
    selected_datasets = [x.strip().upper() for x in args.datasets.split(",") if x.strip()]
    alias = {"NY": "OSM-NY", "OSM-NY": "OSM-NY", "SG": "OSM-SG", "OSM-SG": "OSM-SG"}
    datasets = {}
    for key in selected_datasets:
        if key not in alias:
            raise ValueError(f"Unknown dataset in --datasets: {key}")
        canonical = alias[key]
        datasets[canonical] = available_datasets[canonical]

    rows = []
    for ds_key, jsonl_path in datasets.items():
        if not jsonl_path or not os.path.isfile(jsonl_path):
            print(f"[SKIP] {ds_key}: no jsonl at {jsonl_path}")
            continue
        print(f"\n[{ds_key}] Loading {jsonl_path} ...")
        items = load_polygon_items(jsonl_path)
        print(f"  Loaded {len(items)} items")

        for run_idx in range(args.num_runs):
            rng_seed = args.eval_seed + run_idx
            gal, qry = select_gallery_and_queries(items, args.gallery_size, args.queries, rng_seed)
            gal_ids = [it["id"] for it in gal]
            qry_ids = [it["id"] for it in qry]
            print(f"  Run {run_idx}: gallery={len(gal)}, queries={len(qry)}")

            for fam_raw, fam in family_specs:
                weight_dir = fam_raw
                if fam == "poly2vec":
                    weight_file = Path(args.weights_root) / ds_key.lower().replace("-", "_") / weight_dir / "model.pt"
                else:
                    weight_file = Path(args.weights_root) / ds_key.lower().replace("-", "_") / weight_dir / "final_model.pth"
                if fam in ("gru", "lstm"):
                    weight_file = Path(args.weights_root) / ds_key.lower().replace("-", "_") / weight_dir / "final.pth"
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
                align_pca = fam == "dae" and not args.no_canonicalization
                is_poly2vec = fam == "poly2vec"

                rng = np.random.RandomState(rng_seed)

                if is_img:
                    gal_img = build_images_from_items(gal, gp, args.img_size, align_pca, args.polyline_no_canonicalization)
                    qry_img = build_images_from_items(qry, gp, args.img_size, align_pca, args.polyline_no_canonicalization)
                    Zdb = get_image_embeddings(model, fam, gal_img, args.embed_batch_size, device)
                    Zq_base = get_image_embeddings(model, fam, qry_img, args.embed_batch_size, device)
                elif is_poly2vec:
                    Zdb = get_poly2vec_embeddings(model, gal, device, args.poly2vec_max_len)
                    Zq_base = get_poly2vec_embeddings(model, qry, device, args.poly2vec_max_len)
                else:
                    # Sequence baselines are trained on normalized coordinates without PCA
                    # canonicalization. Keep eval protocol aligned with training.
                    gal_seq, gal_len = build_seqs_from_items(gal, gp, args.seq_len, align_pca=False, polyline_no_canonicalization=args.polyline_no_canonicalization)
                    qry_seq, qry_len = build_seqs_from_items(qry, gp, args.seq_len, align_pca=False, polyline_no_canonicalization=args.polyline_no_canonicalization)
                    Zdb = get_seq_embeddings(model, gal_seq, gal_len, args.embed_batch_size, device)
                    Zq_base = get_seq_embeddings(model, qry_seq, qry_len, args.embed_batch_size, device)

                base_ev = retrieval_metrics(Zq_base, Zdb, qry_ids, gal_ids)
                base_topk = None
                for sigma in args.sigmas:
                    rng = np.random.RandomState(rng_seed)
                    qry_dist = []
                    for it in qry:
                        c = np.asarray(it["coords"], dtype=np.float32)
                        d = distort_coords(c, float(sigma), rng).tolist()
                        qry_dist.append({"id": it["id"], "coords": d, "type": it["type"]})

                    if is_img:
                        q_img_dist = build_images_from_items(qry_dist, gp, args.img_size, align_pca, args.polyline_no_canonicalization)
                        Zq_d = get_image_embeddings(model, fam, q_img_dist, args.embed_batch_size, device)
                    elif is_poly2vec:
                        Zq_d = get_poly2vec_embeddings(model, qry_dist, device, args.poly2vec_max_len)
                    else:
                        q_seq_d, q_len_d = build_seqs_from_items(qry_dist, gp, args.seq_len, align_pca=False, polyline_no_canonicalization=args.polyline_no_canonicalization)
                        Zq_d = get_seq_embeddings(model, q_seq_d, q_len_d, args.embed_batch_size, device)

                    ev = retrieval_metrics(Zq_d, Zdb, qry_ids, gal_ids)
                    j10 = jaccard_topk(Zq_base, Zq_d, Zdb, args.jaccard_k)
                    rows.append({
                        "dataset": ds_key,
                        "run": run_idx,
                        "model": display_name[fam_raw],
                        "sigma": float(sigma),
                        "recall@1": ev["recall@1"],
                        "mrr": ev["mrr"],
                        "mean_rank": ev["mean_rank"],
                        "jaccard@10": j10,
                    })

    df = pd.DataFrame(rows)
    detail_path = out_dir / "noise_detail.csv"
    df.to_csv(detail_path, index=False)

    grp = df.groupby(["dataset", "model", "sigma"]).agg(
        r1_mean=("recall@1", "mean"),
        r1_std=("recall@1", "std"),
        mrr_mean=("mrr", "mean"),
        mrr_std=("mrr", "std"),
        mr_mean=("mean_rank", "mean"),
        mr_std=("mean_rank", "std"),
        j10_mean=("jaccard@10", "mean"),
        j10_std=("jaccard@10", "std"),
    ).reset_index()

    sum_path = out_dir / "noise_summary.csv"
    grp.to_csv(sum_path, index=False)

    print(f"\nSaved: {detail_path}")
    print(f"Saved: {sum_path}")

    print("\n" + "=" * 75)
    print("NOISE ROBUSTNESS SUMMARY")
    print("=" * 75)
    print(f"{'Dataset':8s} {'Model':5s} {'Sigma':6s} | {'R@1':>7}  {'MRR':>7}  {'J@10':>7}")
    print("-" * 75)
    for _, row in grp.sort_values(["dataset", "model", "sigma"]).iterrows():
        print(f"{row['dataset']:8s} {row['model']:5s} {row['sigma']:6.3f} | "
              f"{row['r1_mean']:7.4f}  {row['mrr_mean']:7.4f}  {row['j10_mean']:7.4f}")
    print("=" * 75)


if __name__ == "__main__":
    main()
