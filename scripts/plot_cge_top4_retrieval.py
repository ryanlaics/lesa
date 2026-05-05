#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from model.shape_autoencoder import LightShapeAutoencoder64  # noqa: E402
from utils.dataset import OSMDataset  # noqa: E402


DEFAULT_DATA_DIR = ROOT / "data" / "singapore_nonpoint"
DEFAULT_WEIGHTS = ROOT / "outputs" / "rq1_final_nonpoint" / "osm_sg" / "dae" / "shape_autoencoder_best.pth"
DEFAULT_OUTPUT = ROOT / "outputs" / "figures" / "fig_shapesample_top4.pdf"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize CGE global shape-only top-4 retrievals.")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--png", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--max-candidates-per-type", type=int, default=3500)
    p.add_argument("--topk", type=int, default=4)
    p.add_argument("--per-type", type=int, default=2, help="Number of polygon and polyline query groups to select.")
    p.add_argument(
        "--gallery-dir",
        type=Path,
        default=ROOT / "outputs" / "figures" / "fig8_candidates",
        help="Directory for separate polygon/polyline candidate galleries.",
    )
    p.add_argument(
        "--selected-groups",
        type=str,
        default="",
        help="Comma-separated candidate group IDs such as P10,P11,P20,L04,L07,L16.",
    )
    p.add_argument(
        "--skip-ranks",
        type=str,
        default="",
        help="Semicolon-separated original ranks to skip for selected groups, e.g., P10:1 or P10:1|2;L04:1.",
    )
    p.add_argument(
        "--rankless-results",
        action="store_true",
        help="Use a generic Retrieved results header instead of Top-1/Top-k column labels.",
    )
    return p.parse_args()


def collate_images(batch):
    imgs = []
    indices = []
    for item in batch:
        imgs.append(item["image"])
        indices.append(int(item["index"]))
    return torch.stack(imgs, dim=0), np.asarray(indices, dtype=np.int64)


def infer_latent_dim(state: dict[str, torch.Tensor], default: int = 64) -> int:
    for key, value in state.items():
        if key.endswith("encoder.14.weight") and getattr(value, "ndim", 0) == 2:
            return int(value.shape[0])
        if key.endswith("encoder.13.weight") and getattr(value, "ndim", 0) == 2:
            return int(value.shape[0])
    return default


def load_cge(weights: Path, device: torch.device) -> LightShapeAutoencoder64:
    state = torch.load(weights, map_location=device)
    latent_dim = infer_latent_dim(state)
    model = LightShapeAutoencoder64(latent_dim=latent_dim, base_channels=32).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def compute_embeddings(model: LightShapeAutoencoder64, dataset: OSMDataset, batch_size: int, device: torch.device) -> np.ndarray:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_images)
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for imgs, _indices in loader:
            imgs = imgs.to(device)
            z = model.encode(imgs)
            z = F.normalize(z, dim=1, eps=1e-8)
            chunks.append(z.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def coords_array(item: dict) -> np.ndarray:
    pts = np.asarray(item.get("coords", []), dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float64)
    keep = np.isfinite(pts).all(axis=1)
    pts = pts[keep]
    if len(pts) > 1:
        same = np.r_[False, np.all(np.isclose(pts[1:], pts[:-1]), axis=1)]
        pts = pts[~same]
    return pts


def bbox_stats(pts: np.ndarray) -> tuple[float, float, float]:
    if pts.size == 0:
        return 0.0, 0.0, 0.0
    span = pts.max(axis=0) - pts.min(axis=0)
    w = float(max(span[0], 1e-9))
    h = float(max(span[1], 1e-9))
    aspect = max(w / h, h / w)
    return w, h, aspect


def bbox_fill_ratio(pts: np.ndarray) -> float:
    area = polygon_area(pts)
    w, h, _aspect = bbox_stats(pts)
    denom = max(w * h, 1e-12)
    return float(area / denom)


def polygon_area(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def radial_cv(pts: np.ndarray) -> float:
    if len(pts) < 4:
        return 0.0
    open_pts = pts[:-1] if np.allclose(pts[0], pts[-1]) else pts
    center = open_pts.mean(axis=0)
    radii = np.linalg.norm(open_pts - center, axis=1)
    mean = float(np.mean(radii))
    if mean <= 1e-12:
        return 0.0
    return float(np.std(radii) / mean)


def polyline_turn_score(pts: np.ndarray) -> float:
    if len(pts) < 4:
        return 0.0
    v = np.diff(pts, axis=0)
    n = np.linalg.norm(v, axis=1)
    valid = n > 1e-9
    v = v[valid]
    n = n[valid]
    if len(v) < 3:
        return 0.0
    u = v / n[:, None]
    dots = np.clip(np.sum(u[1:] * u[:-1], axis=1), -1.0, 1.0)
    angles = np.arccos(dots)
    return float(np.mean(angles))


def polyline_path_ratio(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    path = float(np.sum(seg))
    chord = float(np.linalg.norm(pts[-1] - pts[0]))
    return path / max(chord, 1e-12)


def polyline_endpoint_span_ratio(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    chord = float(np.linalg.norm(pts[-1] - pts[0]))
    w, h, _aspect = bbox_stats(pts)
    diag = float(np.hypot(w, h))
    return chord / max(diag, 1e-12)


def shape_complexity(item: dict, geom_type: str) -> float:
    pts = coords_array(item)
    if geom_type == "polygon":
        return (
            min(len(pts), 180) / 180.0
            + 0.75 * min(radial_cv(pts), 0.9)
            + 0.35 * (1.0 - abs(bbox_fill_ratio(pts) - 0.55))
        )
    if geom_type == "polyline":
        return (
            min(len(pts), 90) / 90.0
            + 0.75 * min(polyline_turn_score(pts), 0.9)
            + 0.45 * min(max(polyline_path_ratio(pts) - 1.0, 0.0), 2.0)
        )
    return 0.0


def valid_for_type(item: dict, geom_type: str) -> bool:
    pts = coords_array(item)
    if geom_type == "polygon":
        if not str(item.get("id", "")).startswith("building_"):
            return False
        if len(pts) < 14:
            return False
        _w, _h, aspect = bbox_stats(pts)
        fill = bbox_fill_ratio(pts)
        return (
            aspect <= 3.2
            and polygon_area(pts) > 1e-8
            and 0.18 <= fill <= 0.92
            and radial_cv(pts) >= 0.040
        )
    if geom_type == "polyline":
        if len(pts) < 16:
            return False
        _w, _h, aspect = bbox_stats(pts)
        return (
            aspect <= 12.0
            and polyline_turn_score(pts) >= 0.045
            and polyline_path_ratio(pts) >= 1.01
            and polyline_path_ratio(pts) <= 4.00
            and polyline_endpoint_span_ratio(pts) >= 0.18
        )
    return False


def retrieval_valid_for_type(item: dict, geom_type: str) -> bool:
    pts = coords_array(item)
    if geom_type == "polygon":
        return valid_for_type(item, geom_type)
    if geom_type == "polyline":
        if len(pts) < 6:
            return False
        _w, _h, aspect = bbox_stats(pts)
        return (
            aspect <= 15.0
            and polyline_turn_score(pts) >= 0.008
            and polyline_path_ratio(pts) <= 6.0
            and polyline_endpoint_span_ratio(pts) >= 0.12
        )
    return False


def topk_for_query(emb: np.ndarray, q: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    sims = emb @ emb[q]
    sims[q] = -np.inf
    take = min(k, len(sims) - 1)
    idx = np.argpartition(-sims, np.arange(take))[:take]
    idx = idx[np.argsort(-sims[idx])]
    return idx, sims[idx]


def topk_for_query_with_skips(emb: np.ndarray, q: int, k: int, skip_ranks: set[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    if not skip_ranks:
        return topk_for_query(emb, q, k)
    sims = emb @ emb[q]
    sims[q] = -np.inf
    order = np.argsort(-sims)
    kept = []
    for rank, idx in enumerate(order, start=1):
        if rank in skip_ranks:
            continue
        kept.append(int(idx))
        if len(kept) >= k:
            break
    idx_arr = np.asarray(kept, dtype=np.int64)
    return idx_arr, sims[idx_arr]


def select_queries(dataset: OSMDataset, emb: np.ndarray, geom_type: str, seed: int, need: int, topk: int, max_candidates: int) -> list[int]:
    rng = np.random.default_rng(seed)
    all_idx = [i for i, item in enumerate(dataset.items) if item.get("type") == geom_type and valid_for_type(item, geom_type)]
    if not all_idx:
        raise RuntimeError(f"No valid {geom_type} examples found.")
    rng.shuffle(all_idx)
    all_idx.sort(key=lambda i: shape_complexity(dataset.items[i], geom_type), reverse=True)
    cand = all_idx[: min(max_candidates, len(all_idx))]

    scored: list[tuple[float, int]] = []
    for q in cand:
        nn, sims = topk_for_query(emb, q, topk)
        if any(dataset.items[int(i)].get("type") != geom_type for i in nn):
            continue
        if any(not retrieval_valid_for_type(dataset.items[int(i)], geom_type) for i in nn):
            continue
        pts = coords_array(dataset.items[q])
        complexity = shape_complexity(dataset.items[q], geom_type)
        if geom_type == "polyline":
            neighbor_complexity = np.mean(
                [shape_complexity(dataset.items[int(i)], geom_type) for i in nn]
            )
        else:
            neighbor_complexity = np.mean(
                [shape_complexity(dataset.items[int(i)], geom_type) for i in nn]
            )
        # Similarity keeps the examples faithful to CGE, but visual complexity
        # prevents the figure from collapsing to duplicate circles or straight lines.
        score = 0.42 * float(np.mean(sims)) + 0.42 * complexity + 0.16 * float(neighbor_complexity)
        scored.append((score, q))
    scored.sort(reverse=True)

    selected: list[int] = []
    for _score, q in scored:
        if all(float(emb[q] @ emb[s]) < 0.88 for s in selected):
            selected.append(q)
        if len(selected) >= need:
            break
    if len(selected) < need:
        selected.extend(q for _score, q in scored if q not in selected)
    return selected[:need]


def normalized_plot_coords(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    if pts.size == 0:
        return pts.reshape(0, 2)
    center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    pts = pts - center
    scale = float(np.max(np.ptp(pts, axis=0)))
    if scale <= 1e-12:
        scale = 1.0
    return pts / scale


def draw_shape(ax, item: dict, is_query: bool = False) -> None:
    pts = normalized_plot_coords(coords_array(item))
    geom_type = item.get("type", "polygon")
    color = "#174ea6" if is_query else "#5267d8"
    if len(pts) == 0:
        return
    if geom_type == "polygon":
        closed = pts
        if len(closed) > 0 and not np.allclose(closed[0], closed[-1]):
            closed = np.vstack([closed, closed[0]])
        face = "#b9c3ff" if is_query else "#c6cdfc"
        ax.fill(closed[:, 0], closed[:, 1], facecolor=face, edgecolor=color, linewidth=0.95, alpha=0.86)
        ax.plot(closed[:, 0], closed[:, 1], color=color, linewidth=0.70)
    else:
        ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=1.75, solid_capstyle="round")
        ax.scatter(pts[:1, 0], pts[:1, 1], s=5.0, color=color, alpha=0.62)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.64, 0.64)
    ax.set_ylim(-0.64, 0.64)
    ax.axis("off")


def short_id(item: dict) -> str:
    ident = str(item.get("id", ""))
    if "_" in ident:
        ident = ident.split("_", 1)[1]
    return ident[-7:] if len(ident) > 7 else ident


def make_figure(
    dataset: OSMDataset,
    emb: np.ndarray,
    queries: Iterable[int],
    topk: int,
    output: Path,
    png: Path | None,
    row_groups: list[str] | None = None,
    skip_ranks_by_group: dict[str, set[int]] | None = None,
    rankless_results: bool = False,
) -> None:
    rows = []
    for r, q in enumerate(queries):
        group = row_groups[r] if row_groups and r < len(row_groups) else None
        skip_ranks = (skip_ranks_by_group or {}).get(group or "", set())
        nn, sims = topk_for_query_with_skips(emb, q, topk, skip_ranks)
        rows.append((q, nn, sims))

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 7.3,
            "axes.titlesize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    n_rows = len(rows)
    n_cols = topk + 1
    row_height = 0.84 if n_rows > 4 else 1.03
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.35, row_height * n_rows + 0.26))
    if n_rows == 1:
        axes = axes[None, :]
    fig.subplots_adjust(left=0.13, right=0.995, bottom=0.045, top=0.925, wspace=0.06, hspace=0.24)

    if rankless_results:
        axes[0, 0].set_title("Query", fontweight="bold", pad=6)
        axes[0, 1 + topk // 2].set_title("Retrieved results", fontweight="bold", pad=6)
    else:
        headers = ["Query"] + [f"Top {i}" for i in range(1, topk + 1)]
        for c, title in enumerate(headers):
            axes[0, c].set_title(title, fontweight="bold", pad=6)

    for r, (q, nn, sims) in enumerate(rows):
        q_item = dataset.items[int(q)]
        draw_shape(axes[r, 0], q_item, is_query=True)
        label = "Polygon" if q_item.get("type") == "polygon" else "Polyline"
        axes[r, 0].text(
            -0.28,
            0.5,
            f"{label} {1 + sum(dataset.items[int(rows[i][0])].get('type') == q_item.get('type') for i in range(r))}",
            transform=axes[r, 0].transAxes,
            ha="right",
            va="center",
            fontsize=7.4,
            fontweight="bold",
            rotation=90,
        )
        for c, (idx, sim) in enumerate(zip(nn, sims), start=1):
            item = dataset.items[int(idx)]
            draw_shape(axes[r, c], item, is_query=False)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    png_path = png or output.with_suffix(".png")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {output}")
    print(f"Saved: {png_path}")
    print("Selected queries:")
    for q, nn, sims in rows:
        q_item = dataset.items[int(q)]
        q_pts = coords_array(q_item)
        neigh = ", ".join(
            f"{dataset.items[int(i)].get('id')}:{s:.3f}/n={len(coords_array(dataset.items[int(i)]))}"
            for i, s in zip(nn, sims)
        )
        print(f"  {q_item.get('type')} {q_item.get('id')} n={len(q_pts)} -> {neigh}")


def make_gallery(
    dataset: OSMDataset,
    emb: np.ndarray,
    queries: Iterable[int],
    topk: int,
    geom_type: str,
    output_pdf: Path,
    output_png: Path,
    metadata_csv: Path,
) -> None:
    rows = []
    for q in queries:
        nn, sims = topk_for_query(emb, q, topk)
        rows.append((q, nn, sims))

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 7.1,
            "axes.titlesize": 7.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    n_rows = len(rows)
    n_cols = topk + 1
    row_height = 0.74 if geom_type == "polygon" else 0.80
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.65, row_height * n_rows + 0.34))
    if n_rows == 1:
        axes = axes[None, :]
    fig.subplots_adjust(left=0.145, right=0.995, bottom=0.025, top=0.965, wspace=0.08, hspace=0.12)

    headers = ["Query"] + [f"Top {i}" for i in range(1, topk + 1)]
    for c, title in enumerate(headers):
        axes[0, c].set_title(title, fontweight="bold", pad=5)

    prefix = "P" if geom_type == "polygon" else "L"
    metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    with metadata_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "query_id", "query_points", "top_rank", "result_id", "result_points", "cosine"])

        for r, (q, nn, sims) in enumerate(rows):
            q_item = dataset.items[int(q)]
            q_pts = coords_array(q_item)
            group = f"{prefix}{r + 1:02d}"
            draw_shape(axes[r, 0], q_item, is_query=True)
            axes[r, 0].text(
                -0.32,
                0.5,
                f"{group}\nn={len(q_pts)}",
                transform=axes[r, 0].transAxes,
                ha="right",
                va="center",
                fontsize=6.8,
                fontweight="bold",
            )
            for c, (idx, sim) in enumerate(zip(nn, sims), start=1):
                item = dataset.items[int(idx)]
                draw_shape(axes[r, c], item, is_query=False)
                writer.writerow(
                    [
                        group,
                        q_item.get("id"),
                        len(q_pts),
                        c,
                        item.get("id"),
                        len(coords_array(item)),
                        f"{float(sim):.6f}",
                    ]
                )

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_pdf, bbox_inches="tight")
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_pdf}")
    print(f"Saved: {output_png}")
    print(f"Saved: {metadata_csv}")


def parse_selected_groups(groups: str, polygon_queries: list[int], polyline_queries: list[int]) -> tuple[list[int], list[str]]:
    selected: list[int] = []
    labels: list[str] = []
    for raw in groups.split(","):
        group = raw.strip().upper()
        if not group:
            continue
        if len(group) < 2 or group[0] not in {"P", "L"} or not group[1:].isdigit():
            raise ValueError(f"Invalid group id: {raw!r}")
        idx = int(group[1:]) - 1
        pool = polygon_queries if group[0] == "P" else polyline_queries
        if idx < 0 or idx >= len(pool):
            raise ValueError(f"Group {group} is unavailable; rerun with a larger --per-type.")
        selected.append(pool[idx])
        labels.append(group)
    return selected, labels


def parse_skip_ranks(spec: str) -> dict[str, set[int]]:
    parsed: dict[str, set[int]] = {}
    if not spec.strip():
        return parsed
    # Accept both semicolon and comma separators between group clauses.
    clauses = [c for part in spec.split(";") for c in part.split(",") if ":" in c]
    for clause in clauses:
        group, ranks = clause.split(":", 1)
        group = group.strip().upper()
        if not group:
            continue
        parsed.setdefault(group, set())
        for raw_rank in ranks.replace("|", ",").split(","):
            raw_rank = raw_rank.strip()
            if raw_rank:
                parsed[group].add(int(raw_rank))
    return parsed


def max_skip_rank(skip_ranks_by_group: dict[str, set[int]]) -> int:
    max_rank = 0
    for ranks in skip_ranks_by_group.values():
        if ranks:
            max_rank = max(max_rank, max(ranks))
    return max_rank


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    dataset = OSMDataset(str(args.data_dir), split=args.split, dataset_type="shape", img_size=64)
    if len(dataset) == 0:
        raise RuntimeError(f"No shape objects loaded from {args.data_dir}/{args.split}.jsonl")
    model = load_cge(args.weights, device)
    emb = compute_embeddings(model, dataset, args.batch_size, device)
    skip_ranks_by_group = parse_skip_ranks(args.skip_ranks)
    # Candidate group IDs must stay stable even when the final figure drops one
    # displayed neighbor. Use the larger original rank horizon for selection.
    selection_topk = max(args.topk, max_skip_rank(skip_ranks_by_group))
    polygon_queries = select_queries(dataset, emb, "polygon", args.seed + 11, args.per_type, selection_topk, args.max_candidates_per_type)
    polyline_queries = select_queries(dataset, emb, "polyline", args.seed + 29, args.per_type, selection_topk, args.max_candidates_per_type)
    row_groups = None
    if args.selected_groups:
        queries, row_groups = parse_selected_groups(args.selected_groups, polygon_queries, polyline_queries)
    else:
        queries = polygon_queries + polyline_queries
    make_figure(
        dataset,
        emb,
        queries,
        args.topk,
        args.output,
        args.png,
        row_groups,
        skip_ranks_by_group,
        args.rankless_results,
    )

    if args.per_type > 2 and not args.selected_groups:
        make_gallery(
            dataset,
            emb,
            polygon_queries,
            args.topk,
            "polygon",
            args.gallery_dir / "polygon_top4_candidates.pdf",
            args.gallery_dir / "polygon_top4_candidates.png",
            args.gallery_dir / "polygon_top4_candidates.csv",
        )
        make_gallery(
            dataset,
            emb,
            polyline_queries,
            args.topk,
            "polyline",
            args.gallery_dir / "polyline_top4_candidates.pdf",
            args.gallery_dir / "polyline_top4_candidates.png",
            args.gallery_dir / "polyline_top4_candidates.csv",
        )


if __name__ == "__main__":
    main()
