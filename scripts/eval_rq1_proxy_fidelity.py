#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from model.shape_autoencoder import LightShapeAutoencoder64  # noqa: E402
from utils.data_processing import GeometryProcessor  # noqa: E402
from utils.rq1_model_utils import infer_shape_latent_dim, unwrap_model_state  # noqa: E402


@dataclass
class ItemRecord:
    obj_id: str
    geom_type: str
    coords: np.ndarray
    canon_coords: np.ndarray
    image: np.ndarray
    embedding: np.ndarray | None = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fidelity of CGE cosine similarity against exact geometric measures.")
    parser.add_argument("--dataset", type=str, default="OSM-SG")
    parser.add_argument("--jsonl", type=Path, default=ROOT / "data" / "singapore_nonpoint" / "test.jsonl")
    parser.add_argument("--weights", type=Path, default=ROOT / "outputs" / "rq1_final_nonpoint" / "osm_sg" / "dae" / "shape_autoencoder_best.pth")
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--gallery-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "rq1_proxy_fidelity")
    return parser.parse_args()


def load_items(jsonl_path: Path, gp: GeometryProcessor) -> list[ItemRecord]:
    items: list[ItemRecord] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            geom_type = str(obj.get("type", "")).lower()
            if geom_type not in {"polygon", "polyline", "linestring", "multilinestring", "line"}:
                continue
            coords = np.asarray(obj.get("coords", obj.get("padded_coordinates", [])), dtype=np.float32)
            if coords.ndim != 2 or coords.shape[0] < 2:
                continue
            canon = gp.canonicalize_geometry(coords, apply_pca=True).astype(np.float32)
            render_type = "polygon" if geom_type == "polygon" else "polyline"
            image = gp.render_geometry_single_channel(canon, render_type).astype(np.float32) / 255.0
            items.append(
                ItemRecord(
                    obj_id=str(obj.get("id", len(items))),
                    geom_type=geom_type,
                    coords=coords,
                    canon_coords=canon,
                    image=image,
                )
            )
    return items


def load_model(weights: Path, device: torch.device) -> LightShapeAutoencoder64:
    latent_dim = infer_shape_latent_dim(str(weights), device, default=64)
    model = LightShapeAutoencoder64(latent_dim=latent_dim, base_channels=32).to(device)
    state = unwrap_model_state(torch.load(weights, map_location=device))
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def embed_items(model: LightShapeAutoencoder64, items: list[ItemRecord], batch_size: int, device: torch.device) -> None:
    outs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            batch = np.stack([it.image[None] for it in items[start:start + batch_size]], axis=0).astype(np.float32)
            tensor = torch.from_numpy(batch).to(device)
            emb = model.encode(tensor).cpu().numpy().astype(np.float32)
            emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
            outs.append(emb)
    all_emb = np.concatenate(outs, axis=0)
    for item, emb in zip(items, all_emb):
        item.embedding = emb


def polygon_iou_single(query_img: np.ndarray, gallery_imgs: np.ndarray) -> np.ndarray:
    q = query_img > 0.5
    g = gallery_imgs > 0.5
    inter = np.logical_and(g, q[None]).sum(axis=(1, 2))
    union = np.logical_or(g, q[None]).sum(axis=(1, 2))
    out = np.zeros(len(gallery_imgs), dtype=np.float32)
    mask = union > 0
    out[mask] = inter[mask] / union[mask]
    return out


def hausdorff_similarity_single(query_coords: np.ndarray, gallery_coords: list[np.ndarray]) -> np.ndarray:
    q = np.asarray(query_coords, dtype=np.float32)
    q_tree = cKDTree(q)
    q_extent = float(np.linalg.norm(q.max(axis=0) - q.min(axis=0)))
    q_extent = max(q_extent, 1e-9)
    sims = np.zeros(len(gallery_coords), dtype=np.float32)
    for i, g in enumerate(gallery_coords):
        g = np.asarray(g, dtype=np.float32)
        g_tree = cKDTree(g)
        d_qg = g_tree.query(q, k=1)[0].max() if len(g) else np.inf
        d_gq = q_tree.query(g, k=1)[0].max() if len(q) else np.inf
        hd = float(max(d_qg, d_gq))
        sims[i] = 1.0 / (1.0 + hd / q_extent)
    return sims


def dcg_at_k(relevances: np.ndarray, k: int) -> float:
    rel = np.asarray(relevances[:k], dtype=np.float64)
    if rel.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, rel.size + 2, dtype=np.float64))
    return float(np.sum((2.0 ** rel - 1.0) / discounts))


def ndcg_at_k(pred_scores: np.ndarray, true_scores: np.ndarray, k: int = 10) -> float:
    pred_order = np.argsort(pred_scores)[::-1]
    ideal_order = np.argsort(true_scores)[::-1]
    pred_rel = true_scores[pred_order]
    ideal_rel = true_scores[ideal_order]
    ideal = dcg_at_k(ideal_rel, k)
    if ideal <= 1e-12:
        return float("nan")
    return dcg_at_k(pred_rel, k) / ideal


def summarize_metric(values: list[float]) -> dict[str, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "median": float("nan")}
    return {"mean": float(np.mean(arr)), "median": float(np.median(arr))}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    gp = GeometryProcessor(img_size=args.img_size)
    items = load_items(args.jsonl, gp)
    if len(items) < args.queries + args.gallery_size:
        raise RuntimeError(f"Not enough items in {args.jsonl} for queries={args.queries}, gallery={args.gallery_size}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(items))
    query_idx = perm[: args.queries]
    gallery_idx = perm[args.queries : args.queries + args.gallery_size]
    query_items = [items[int(i)] for i in query_idx]
    gallery_items = [items[int(i)] for i in gallery_idx]

    model = load_model(args.weights, device)
    embed_items(model, query_items + gallery_items, batch_size=256, device=device)

    gallery_embeddings = np.stack([it.embedding for it in gallery_items], axis=0).astype(np.float32)
    gallery_images = np.stack([it.image for it in gallery_items], axis=0).astype(np.float32)
    gallery_coords = [it.canon_coords for it in gallery_items]

    rows: list[dict] = []
    iou_spearman: list[float] = []
    iou_kendall: list[float] = []
    iou_ndcg: list[float] = []
    haus_spearman: list[float] = []
    haus_kendall: list[float] = []
    haus_ndcg: list[float] = []

    for q in query_items:
        proxy_scores = gallery_embeddings @ np.asarray(q.embedding, dtype=np.float32)
        iou_scores = polygon_iou_single(q.image, gallery_images)
        haus_scores = hausdorff_similarity_single(q.canon_coords, gallery_coords)

        sp_iou = spearmanr(proxy_scores, iou_scores).statistic
        kt_iou = kendalltau(proxy_scores, iou_scores).statistic
        nd_iou = ndcg_at_k(proxy_scores, iou_scores, k=10)
        sp_haus = spearmanr(proxy_scores, haus_scores).statistic
        kt_haus = kendalltau(proxy_scores, haus_scores).statistic
        nd_haus = ndcg_at_k(proxy_scores, haus_scores, k=10)

        iou_spearman.append(float(sp_iou))
        iou_kendall.append(float(kt_iou))
        iou_ndcg.append(float(nd_iou))
        haus_spearman.append(float(sp_haus))
        haus_kendall.append(float(kt_haus))
        haus_ndcg.append(float(nd_haus))

        rows.append(
            {
                "query_id": q.obj_id,
                "iou_spearman": float(sp_iou),
                "iou_kendall": float(kt_iou),
                "iou_ndcg@10": float(nd_iou),
                "haus_spearman": float(sp_haus),
                "haus_kendall": float(kt_haus),
                "haus_ndcg@10": float(nd_haus),
            }
        )

    summary = {
        "dataset": args.dataset,
        "jsonl": str(args.jsonl),
        "weights": str(args.weights),
        "queries": int(args.queries),
        "gallery_size": int(args.gallery_size),
        "seed": int(args.seed),
        "iou": {
            "spearman": summarize_metric(iou_spearman),
            "kendall": summarize_metric(iou_kendall),
            "ndcg@10": summarize_metric(iou_ndcg),
        },
        "hausdorff": {
            "spearman": summarize_metric(haus_spearman),
            "kendall": summarize_metric(haus_kendall),
            "ndcg@10": summarize_metric(haus_ndcg),
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"proxy_fidelity_{args.dataset.lower().replace('-', '_')}_q{args.queries}_g{args.gallery_size}_s{args.seed}"
    summary_path = args.output_dir / f"{stem}_summary.json"
    detail_path = args.output_dir / f"{stem}_detail.csv"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with detail_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved: {summary_path}")
    print(f"Saved: {detail_path}")


if __name__ == "__main__":
    main()
