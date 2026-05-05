#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

import sys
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


@dataclass
class BaselineConfig:
    name: str
    family: str
    weights: str


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", type=str, default="OSM-SG,OSM-NY")
    p.add_argument("--sg-jsonl", type=str, default=str(ROOT / "data/singapore_nonpoint/test.jsonl"))
    p.add_argument("--ny-jsonl", type=str, default=str(ROOT / "data/newyork_nonpoint/test.jsonl"))
    p.add_argument("--out-dir", type=str, default=str(ROOT / "outputs/rotation_invariance_eval"))
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--gallery-size", type=int, default=100000)
    p.add_argument("--queries", type=int, default=500)
    p.add_argument("--max-items", type=int, default=0)
    p.add_argument("--jaccard-k", type=int, default=10)
    p.add_argument("--embed-batch-size", type=int, default=1024)
    p.add_argument("--num-runs", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--angles", type=str, default="15,30,45,60,75,90")
    p.add_argument("--models", type=str, default="gru,lstm,cl,poly2vec,dae")
    p.add_argument("--dae-weights", type=str, default="")
    p.add_argument("--vae-weights", type=str, default="")
    p.add_argument("--cl-weights", type=str, default="")
    p.add_argument("--cl-novel-weights", type=str, default="")
    p.add_argument("--poly2vec-weights", type=str, default="")
    p.add_argument("--gru-weights", type=str, default="")
    p.add_argument("--lstm-weights", type=str, default="")
    p.add_argument("--poly2vec-max-len", type=int, default=128)
    p.add_argument("--img-latent-dim", type=int, default=64)
    p.add_argument("--cl-proj-dim", type=int, default=64)
    p.add_argument("--seq-hidden-dim", type=int, default=128)
    p.add_argument("--seq-latent-dim", type=int, default=64)
    p.add_argument("--seq-num-layers", type=int, default=1)
    p.add_argument("--allow-missing-weights", action="store_true")
    p.add_argument("--no-canonicalization", action="store_true",
                   help="Disable PCA canonicalization for DAE/CGE to match the No-Canon protocol.")
    p.add_argument("--polyline-no-canonicalization", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--paper-protocol", action="store_true")
    return p.parse_args()


def apply_paper_protocol(args):
    if not args.paper_protocol:
        return args
    args.datasets = "OSM-SG,OSM-NY"
    args.models = "gru,lstm,cl,poly2vec,dae"
    args.gallery_size = 100000
    args.angles = "15,30,45,60,75,90"
    args.jaccard_k = 10
    args.num_runs = max(int(args.num_runs), 3)
    return args


def choose_device(device_arg: str):
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_arg)


def dataset_path_map(args):
    return {
        "OSM-SG": args.sg_jsonl,
        "OSM-NY": args.ny_jsonl,
    }


def clean_coords(raw_coords):
    pts = np.asarray(raw_coords, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        return np.zeros((0, 2), dtype=np.float32)
    if pts.shape[0] == 0:
        return pts
    keep = ~((np.abs(pts[:, 0]) < 1e-12) & (np.abs(pts[:, 1]) < 1e-12))
    pts2 = pts[keep]
    if pts2.shape[0] >= 3:
        return pts2
    return pts


def load_polygon_items(jsonl_path: str, max_items: int = 0):
    items = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_items > 0 and len(items) >= max_items:
                break
            if not line.strip():
                continue
            obj = json.loads(line)
            geom_type = obj.get("type", "")
            if geom_type == "point":
                continue
            raw = obj.get("coords", None)
            if raw is None:
                raw = obj.get("padded_coordinates", [])
            coords = clean_coords(raw)
            if coords.shape[0] < 2:
                continue
            oid = str(obj.get("id", f"item_{i}"))
            items.append({"id": oid, "coords": coords, "type": geom_type})
    uniq = {}
    for it in items:
        if it["id"] not in uniq:
            uniq[it["id"]] = it
    return list(uniq.values())


def rotate_coords(coords: np.ndarray, angle_deg: float):
    x = np.asarray(coords, dtype=np.float32)
    c = x.mean(axis=0, keepdims=True)
    t = math.radians(float(angle_deg))
    ct = math.cos(t)
    st = math.sin(t)
    r = np.array([[ct, -st], [st, ct]], dtype=np.float32)
    y = (x - c) @ r.T + c
    return y.astype(np.float32)


def canonicalize_coords(coords: np.ndarray, gp: GeometryProcessor, align_pca: bool):
    x = np.asarray(coords, dtype=np.float32)
    if align_pca:
        x = gp.pca_align_only(x)
    y = gp.normalize_to_unit_range(x.astype(np.float32))
    return y.astype(np.float32)


def resolve_align_pca(align_pca: bool, geom_type: str, polyline_no_canonicalization: bool):
    if not align_pca:
        return False
    if polyline_no_canonicalization and str(geom_type).lower() in {"polyline", "linestring", "multilinestring", "line"}:
        return False
    return True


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
    t0 = s[idx]
    t1 = s[idx + 1]
    alpha = (t - t0) / np.maximum(t1 - t0, 1e-8)
    out = x[idx] + (x[idx + 1] - x[idx]) * alpha[:, None]
    return out.astype(np.float32), seq_len


def build_image_tensor(items: List[dict], gp: GeometryProcessor, img_size: int, align_pca: bool, polyline_no_canonicalization: bool = False):
    arr = []
    for it in items:
        c = it["coords"]
        geom_type = it.get("type", "polygon")
        local = canonicalize_coords(c, gp, resolve_align_pca(align_pca, geom_type, polyline_no_canonicalization))
        render_type = "polygon" if geom_type == "polygon" else "polyline"
        img = gp.render_geometry_single_channel(local, render_type).astype(np.float32) / 255.0
        arr.append(img[None])
    if not arr:
        return np.zeros((0, 1, img_size, img_size), dtype=np.float32)
    return np.stack(arr, axis=0).astype(np.float32)


def build_seq_tensor(items: List[dict], gp: GeometryProcessor, seq_len: int, align_pca: bool, polyline_no_canonicalization: bool = False):
    seqs = []
    lens = []
    for it in items:
        c = it["coords"]
        local = canonicalize_coords(c, gp, resolve_align_pca(align_pca, it.get("type", "polygon"), polyline_no_canonicalization))
        s, l = resample_polyline(local, seq_len)
        seqs.append(s)
        lens.append(l)
    if not seqs:
        return np.zeros((0, seq_len, 2), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.stack(seqs, axis=0).astype(np.float32), np.asarray(lens, dtype=np.int64)


def row_normalize(z: np.ndarray):
    n = np.linalg.norm(z, axis=1, keepdims=True) + 1e-9
    return (z / n).astype(np.float32)


def load_state(model: torch.nn.Module, path: str, device: torch.device):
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


def embed_image_model(model, family: str, images_np: np.ndarray, batch_size: int, device: torch.device):
    if images_np.size == 0:
        return np.zeros((0, 1), dtype=np.float32)
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, images_np.shape[0], batch_size):
            xb = torch.from_numpy(images_np[i:i + batch_size]).to(device)
            if family in ("dae", "cl", "cl_novel"):
                zb = model.encode(xb)
                if isinstance(zb, tuple):
                    zb = zb[0]
                zb = zb.cpu().numpy()
            elif family in ("vae",):
                mu, _ = model.encode(xb)
                zb = mu.cpu().numpy()
            outs.append(zb)
    z = np.concatenate(outs, axis=0)
    return row_normalize(z)


def embed_seq_model(model, seq_np: np.ndarray, len_np: np.ndarray, batch_size: int, device: torch.device):
    if seq_np.size == 0:
        return np.zeros((0, 1), dtype=np.float32)
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, seq_np.shape[0], batch_size):
            xb = torch.from_numpy(seq_np[i:i + batch_size]).to(device)
            lb = torch.from_numpy(len_np[i:i + batch_size]).to(device)
            z = model.encode(xb, lb).cpu().numpy()
            outs.append(z)
    z = np.concatenate(outs, axis=0)
    return row_normalize(z)


def embed_poly2vec_model(model, items: List[dict], device: torch.device, max_len: int):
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


def evaluate_rank_and_jaccard(Zq: np.ndarray, Zdb: np.ndarray, q_ids: List[str], gal_ids: List[str], k: int, base_topk=None):
    id_to_pos = {gid: i for i, gid in enumerate(gal_ids)}
    r1 = 0.0
    mrr = 0.0
    mean_rank = 0.0
    n = 0
    topk_cur = []
    jacc = []
    for i, qid in enumerate(q_ids):
        gt = id_to_pos.get(qid, None)
        if gt is None:
            continue
        s = Zdb @ Zq[i]
        gt_s = float(s[gt])
        rank = 1 + int(np.sum(s > gt_s))
        mean_rank += float(rank)
        if rank == 1:
            r1 += 1.0
        mrr += 1.0 / float(rank)
        kk = min(k, s.shape[0])
        idx = np.argpartition(s, -kk)[-kk:]
        idx = idx[np.argsort(s[idx])[::-1]]
        topk_cur.append(idx.astype(np.int64))
        if base_topk is not None:
            a = set(base_topk[i].tolist())
            b = set(idx.tolist())
            inter = len(a & b)
            uni = len(a | b)
            jacc.append(float(inter) / float(max(uni, 1)))
        n += 1
    n = max(n, 1)
    out = {
        "R@1": float(r1) / float(n),
        "MRR": float(mrr) / float(n),
        "J@10": float(np.mean(jacc)) if base_topk is not None and len(jacc) > 0 else float("nan"),
        "mean_rank": float(mean_rank) / float(n),
        "topk": topk_cur,
        "n_eval": int(n),
    }
    return out


def model_from_config(cfg: BaselineConfig, args, device: torch.device):
    if cfg.family == "dae":
        latent_dim = infer_shape_latent_dim(cfg.weights, device, default=args.img_latent_dim)
        m = LightShapeAutoencoder64(latent_dim=latent_dim, base_channels=32).to(device)
    elif cfg.family == "vae":
        latent_dim = infer_shape_latent_dim(cfg.weights, device, default=args.img_latent_dim)
        m = LightShapeVAE64(latent_dim=latent_dim, base_channels=32).to(device)
    elif cfg.family in ("cl", "cl_novel"):
        latent_dim = infer_shape_latent_dim(cfg.weights, device, default=args.img_latent_dim)
        proj_dim = infer_cl_proj_dim(cfg.weights, device, default=args.cl_proj_dim)
        m = ContrastiveShapeEncoder64(latent_dim=latent_dim, proj_dim=proj_dim, base_channels=32).to(device)
    elif cfg.family == "poly2vec":
        return build_poly2vec_model(cfg.weights, device)
    elif cfg.family == "gru":
        hidden_dim, latent_dim, num_layers = infer_seq_model_config(
            cfg.weights,
            device,
            default_hidden=args.seq_hidden_dim,
            default_latent=args.seq_latent_dim,
            default_num_layers=args.seq_num_layers,
        )
        m = SeqGRUPointAE(input_dim=2, hidden_dim=hidden_dim, latent_dim=latent_dim, num_layers=num_layers).to(device)
    elif cfg.family == "lstm":
        hidden_dim, latent_dim, num_layers = infer_seq_model_config(
            cfg.weights,
            device,
            default_hidden=args.seq_hidden_dim,
            default_latent=args.seq_latent_dim,
            default_num_layers=args.seq_num_layers,
        )
        m = SeqLSTMPointAE(input_dim=2, hidden_dim=hidden_dim, latent_dim=latent_dim, num_layers=num_layers).to(device)
    else:
        raise ValueError(cfg.family)
    return load_state(m, cfg.weights, device)


def infer_weight(defaults: List[str], given: str):
    if given and os.path.isfile(given):
        return given
    for p in defaults:
        if os.path.isfile(p):
            return p
    return ""


def build_baselines(args):
    models = [x.strip().lower() for x in args.models.split(",") if x.strip()]
    cfgs = []
    missing = []
    dae_w = infer_weight([str(ROOT / "outputs/shape_autoencoder_cnn/shape_autoencoder_best.pth"), str(ROOT / "outputs/shape_autoencoder_cnn/final_model.pth")], args.dae_weights)
    vae_w = infer_weight([], args.vae_weights)
    cl_w = infer_weight([], args.cl_weights)
    cl_novel_w = infer_weight([], args.cl_novel_weights)
    p2v_w = infer_weight([], args.poly2vec_weights)
    gru_w = infer_weight([], args.gru_weights)
    lstm_w = infer_weight([], args.lstm_weights)
    mapping = {
        "dae": BaselineConfig("DAE", "dae", dae_w),
        "vae": BaselineConfig("VAE", "vae", vae_w),
        "cl": BaselineConfig("CL", "cl", cl_w),
        "cl_novel": BaselineConfig("CL_novel", "cl_novel", cl_novel_w),
        "poly2vec": BaselineConfig("Poly2Vec-Recon", "poly2vec", p2v_w),
        "gru": BaselineConfig("GRU", "gru", gru_w),
        "lstm": BaselineConfig("LSTM", "lstm", lstm_w),
    }
    for m in models:
        if m not in mapping:
            continue
        if mapping[m].weights:
            cfgs.append(mapping[m])
        else:
            missing.append(mapping[m].name)
    return cfgs, missing


def parse_angle_specs(s: str):
    out = []
    for x in [v.strip().lower() for v in s.split(",") if v.strip()]:
        if x in ("random", "rand", "u360"):
            out.append(("Random", "random", None))
        else:
            deg = float(x.replace("deg", ""))
            out.append((f"{int(deg)}°", "fixed", float(deg)))
    return out


def select_gallery_and_queries(items: List[dict], gallery_size: int, queries: int, seed: int):
    rng = np.random.RandomState(seed)
    n = len(items)
    g = min(gallery_size, n)
    gal_idx = rng.choice(np.arange(n), size=g, replace=False)
    q = min(queries, g)
    q_idx = rng.choice(gal_idx, size=q, replace=False)
    return gal_idx.astype(np.int64), q_idx.astype(np.int64)


def build_rotated_queries(raw_items: List[dict], spec: Tuple[str, str, float], seed: int):
    _, mode, deg = spec
    rng = np.random.RandomState(seed)
    out = []
    for it in raw_items:
        c = it["coords"]
        if mode == "random":
            a = float(rng.uniform(0.0, 360.0))
        else:
            a = float(deg)
        out.append({"id": it["id"], "type": it.get("type", "polygon"), "coords": rotate_coords(c, a)})
    return out


def validate_results(rows: List[dict], num_runs: int, angle_labels: List[str]):
    problems = []
    for r in rows:
        for k in ("R@1", "MRR", "J@10"):
            v = float(r[k])
            if not np.isfinite(v):
                problems.append(f"non_finite:{r['dataset']}:{r['model']}:{r['angle']}:{k}")
            if v < -1e-9 or v > 1.0 + 1e-9:
                problems.append(f"out_of_range:{r['dataset']}:{r['model']}:{r['angle']}:{k}:{v}")
    group = {}
    for r in rows:
        key = (r["dataset"], r["model"], r["angle"])
        group[key] = group.get(key, 0) + 1
    for key, c in group.items():
        if c != num_runs:
            problems.append(f"missing_runs:{key}:{c}")
    return {
        "passed": len(problems) == 0,
        "problems": problems,
        "expected_runs_per_cell": int(num_runs),
        "angles": angle_labels,
    }


def summarize(rows: List[dict]):
    agg = {}
    for r in rows:
        key = (r["dataset"], r["model"], r["angle"])
        agg.setdefault(key, {"R@1": [], "MRR": [], "J@10": [], "n_gallery": r["n_gallery"], "n_query": r["n_query"]})
        agg[key]["R@1"].append(float(r["R@1"]))
        agg[key]["MRR"].append(float(r["MRR"]))
        agg[key]["J@10"].append(float(r["J@10"]))
    out = []
    for (ds, m, a), v in agg.items():
        out.append({
            "dataset": ds,
            "model": m,
            "angle": a,
            "R@1_mean": float(np.mean(v["R@1"])),
            "R@1_std": float(np.std(v["R@1"])),
            "MRR_mean": float(np.mean(v["MRR"])),
            "MRR_std": float(np.std(v["MRR"])),
            "J@10_mean": float(np.mean(v["J@10"])),
            "J@10_std": float(np.std(v["J@10"])),
            "n_gallery": int(v["n_gallery"]),
            "n_query": int(v["n_query"]),
        })
    out.sort(key=lambda x: (x["dataset"], x["model"], x["angle"]))
    return out


def write_csv(path: Path, rows: List[dict]):
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def make_table_rows(summary_rows: List[dict], dataset: str, models_order: List[str], angle_order: List[str]):
    idx = {}
    for r in summary_rows:
        if r["dataset"] != dataset:
            continue
        idx[(r["model"], r["angle"])] = r
    out = []
    for m in models_order:
        row = {"Model": m}
        for a in angle_order:
            rr = idx.get((m, a), None)
            if rr is None:
                row[f"{a}_R@1"] = ""
                row[f"{a}_MRR"] = ""
                row[f"{a}_J@10"] = ""
            else:
                row[f"{a}_R@1"] = f"{rr['R@1_mean']:.4f}"
                row[f"{a}_MRR"] = f"{rr['MRR_mean']:.4f}"
                row[f"{a}_J@10"] = f"{rr['J@10_mean']:.4f}"
        out.append(row)
    return out


def main():
    args = parse_args()
    args = apply_paper_protocol(args)
    device = choose_device(args.device)
    out_root = Path(args.out_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root.mkdir(parents=True, exist_ok=True)
    gp = GeometryProcessor(img_size=int(args.img_size))
    ds_paths = dataset_path_map(args)
    selected_datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    baselines, missing = build_baselines(args)
    if missing and not args.allow_missing_weights:
        raise RuntimeError(f"Missing weights for requested models: {', '.join(missing)}")
    if not baselines:
        raise RuntimeError("No valid baseline weights found. Please provide --*-weights.")
    angle_specs = parse_angle_specs(args.angles)
    angle_labels = [x[0] for x in angle_specs]
    per_run_rows = []
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    for ds in selected_datasets:
        jsonl = ds_paths.get(ds, "")
        if not jsonl or not os.path.isfile(jsonl):
            raise FileNotFoundError(f"{ds} jsonl missing: {jsonl}")
        items = load_polygon_items(jsonl, max_items=int(args.max_items))
        if len(items) == 0:
            raise RuntimeError(f"{ds} has no valid non-point shape samples")
        for run in range(int(args.num_runs)):
            run_seed = int(args.seed + run * 9973 + (17 if ds == "OSM-NY" else 31))
            gal_idx, q_idx = select_gallery_and_queries(items, int(args.gallery_size), int(args.queries), run_seed)
            gallery_items = [items[i] for i in gal_idx.tolist()]
            query_items = [items[i] for i in q_idx.tolist()]
            gallery_ids = [it["id"] for it in gallery_items]
            query_ids = [it["id"] for it in query_items]
            for b in baselines:
                model = model_from_config(b, args, device)
                if b.family == "dae":
                    dae_align_pca = not args.no_canonicalization
                    gal_img = build_image_tensor(gallery_items, gp, int(args.img_size), dae_align_pca, args.polyline_no_canonicalization)
                    qry_img_clean = build_image_tensor(query_items, gp, int(args.img_size), dae_align_pca, args.polyline_no_canonicalization)
                    Zdb = embed_image_model(model, b.family, gal_img, int(args.embed_batch_size), device)
                    Zq_base = embed_image_model(model, b.family, qry_img_clean, int(args.embed_batch_size), device)
                elif b.family in ("vae", "cl", "cl_novel"):
                    gal_img = build_image_tensor(gallery_items, gp, int(args.img_size), False, args.polyline_no_canonicalization)
                    qry_img_clean = build_image_tensor(query_items, gp, int(args.img_size), False, args.polyline_no_canonicalization)
                    Zdb = embed_image_model(model, b.family, gal_img, int(args.embed_batch_size), device)
                    Zq_base = embed_image_model(model, b.family, qry_img_clean, int(args.embed_batch_size), device)
                elif b.family == "poly2vec":
                    Zdb = embed_poly2vec_model(model, gallery_items, device, int(args.poly2vec_max_len))
                    Zq_base = embed_poly2vec_model(model, query_items, device, int(args.poly2vec_max_len))
                else:
                    gal_seq, gal_len = build_seq_tensor(gallery_items, gp, int(args.seq_len), False, args.polyline_no_canonicalization)
                    qry_seq_clean, qry_len_clean = build_seq_tensor(query_items, gp, int(args.seq_len), False, args.polyline_no_canonicalization)
                    Zdb = embed_seq_model(model, gal_seq, gal_len, int(args.embed_batch_size), device)
                    Zq_base = embed_seq_model(model, qry_seq_clean, qry_len_clean, int(args.embed_batch_size), device)
                base_eval = evaluate_rank_and_jaccard(Zq_base, Zdb, query_ids, gallery_ids, int(args.jaccard_k), base_topk=None)
                base_topk = base_eval["topk"]

                for spec in angle_specs:
                    label = spec[0]
                    q_rot = build_rotated_queries(query_items, spec, run_seed + 123)
                    if b.family == "dae":
                        q_rot_in = build_image_tensor(q_rot, gp, int(args.img_size), dae_align_pca, args.polyline_no_canonicalization)
                        Zq_rot = embed_image_model(model, b.family, q_rot_in, int(args.embed_batch_size), device)
                    elif b.family in ("vae", "cl", "cl_novel"):
                        q_rot_in = build_image_tensor(q_rot, gp, int(args.img_size), False, args.polyline_no_canonicalization)
                        Zq_rot = embed_image_model(model, b.family, q_rot_in, int(args.embed_batch_size), device)
                    elif b.family == "poly2vec":
                        Zq_rot = embed_poly2vec_model(model, q_rot, device, int(args.poly2vec_max_len))
                    else:
                        q_rot_seq, q_rot_len = build_seq_tensor(q_rot, gp, int(args.seq_len), False, args.polyline_no_canonicalization)
                        Zq_rot = embed_seq_model(model, q_rot_seq, q_rot_len, int(args.embed_batch_size), device)
                    ev = evaluate_rank_and_jaccard(Zq_rot, Zdb, query_ids, gallery_ids, int(args.jaccard_k), base_topk=base_topk)
                    per_run_rows.append({
                        "dataset": ds,
                        "run": run,
                        "model": b.name,
                        "angle": label,
                        "R@1": ev["R@1"],
                        "MRR": ev["MRR"],
                        "J@10": ev["J@10"],
                        "mean_rank": ev["mean_rank"],
                        "weights": b.weights,
                        "n_gallery": len(gallery_ids),
                        "n_query": len(query_ids),
                    })

    summary_rows = summarize(per_run_rows)
    validation = validate_results(per_run_rows, int(args.num_runs), angle_labels)
    write_csv(out_root / "rotation_per_run.csv", per_run_rows)
    write_csv(out_root / "rotation_summary.csv", summary_rows)

    model_order = ["GRU", "LSTM", "VAE", "CL", "Poly2Vec-Recon", "DAE"]
    for ds in selected_datasets:
        rows = make_table_rows(summary_rows, ds, model_order, angle_labels)
        write_csv(out_root / f"rotation_table_{ds.replace('-', '_')}.csv", rows)

    meta = {
        "created_at": datetime.now().isoformat(),
        "params": vars(args),
        "device": str(device),
        "datasets": selected_datasets,
        "models": [b.__dict__ for b in baselines],
        "missing_models": missing,
        "angles": angle_labels,
        "validation": validation,
        "paper_protocol": bool(args.paper_protocol),
    }
    with (out_root / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"output_dir={out_root}")
    print(f"rows_per_run={len(per_run_rows)}")
    print(f"rows_summary={len(summary_rows)}")
    print(f"validation_passed={validation['passed']}")


if __name__ == "__main__":
    main()
