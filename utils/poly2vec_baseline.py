from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def _poly2vec_roots() -> list[Path]:
    return [
        ROOT / "poly2vec-main" / "poly2vec-main",
        ROOT / "poly2vec-main",
        ROOT / "poly2vec",
    ]


def load_poly2vec_class():
    last_error = None
    for root in _poly2vec_roots():
        if not root.exists():
            continue
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            module = importlib.import_module("models.poly2vec")
            return module.Poly2Vec, None
        except Exception as exc:  # pragma: no cover - environment dependent
            last_error = exc
    return None, last_error


def poly2vec_is_available() -> tuple[bool, str | None]:
    cls, err = load_poly2vec_class()
    if cls is None:
        return False, None if err is None else str(err)
    return True, None


def build_poly2vec_args(
    d_out: int = 64,
    d_hid: int = 128,
    dropout: float = 0.1,
    n_freqs: int = 16,
    w_min: float = 0.5,
    w_max: float = 20.0,
    fusion: str = "concat",
):
    nx = 2 * n_freqs + 1
    ny = n_freqs if (n_freqs % 2 == 0) else (n_freqs + 1)
    return SimpleNamespace(
        fusion=fusion,
        dropout=float(dropout),
        d_hid=int(d_hid),
        d_out=int(d_out),
        gfm_params={"n_freqs": int(n_freqs), "w_min": float(w_min), "w_max": float(w_max)},
        d_input=int(nx * ny),
    )


def load_poly2vec_state_dict(state_dict: dict) -> dict:
    if isinstance(state_dict, dict):
        for key in ("model_state_dict", "state_dict", "model", "encoder_state_dict"):
            nested = state_dict.get(key)
            if isinstance(nested, dict):
                return nested
    return state_dict


def infer_poly2vec_out_dim(state_dict: dict, default: int = 64) -> int:
    state_dict = load_poly2vec_state_dict(state_dict)
    if isinstance(state_dict, dict):
        weight = state_dict.get("nn.3.weight")
        if weight is not None and getattr(weight, "ndim", 0) == 2:
            return int(weight.shape[0])
    return int(default)


def build_poly2vec_encoder(
    device: torch.device | str,
    d_out: int = 64,
    d_hid: int = 128,
    dropout: float = 0.1,
    n_freqs: int = 16,
    w_min: float = 0.5,
    w_max: float = 20.0,
    fusion: str = "concat",
):
    poly2vec_cls, err = load_poly2vec_class()
    if poly2vec_cls is None:
        raise RuntimeError(f"poly2vec-main unavailable: {err}")
    args = build_poly2vec_args(
        d_out=d_out,
        d_hid=d_hid,
        dropout=dropout,
        n_freqs=n_freqs,
        w_min=w_min,
        w_max=w_max,
        fusion=fusion,
    )
    return poly2vec_cls(args, device), args


def map_geom_type(geom_type: str) -> str:
    gt = str(geom_type).lower()
    if gt in {"polygon", "multipolygon"}:
        return "polygons"
    if gt in {"polyline", "linestring", "multilinestring", "line"}:
        return "polylines"
    if gt == "point":
        return "points"
    raise ValueError(f"Unsupported geometry type for Poly2Vec: {geom_type}")


def normalize_shape_coords(coords: np.ndarray) -> np.ndarray:
    pts = np.asarray(coords, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        return np.zeros((2, 2), dtype=np.float32)
    if pts.shape[0] == 0:
        return np.zeros((2, 2), dtype=np.float32)
    if pts.shape[0] == 1:
        return np.repeat(pts, 2, axis=0).astype(np.float32)
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    span = np.max(np.max(centered, axis=0) - np.min(centered, axis=0))
    if span <= 1e-6:
        return centered.astype(np.float32)
    return (centered / (0.5 * span)).astype(np.float32)


def resample_shape_coords(
    coords: np.ndarray,
    seq_len: int,
    close_ring: bool = False,
) -> np.ndarray:
    pts = np.asarray(coords, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0:
        return np.zeros((seq_len, 2), dtype=np.float32)
    if close_ring and pts.shape[0] >= 2 and np.linalg.norm(pts[0] - pts[-1]) > 1e-6:
        pts = np.concatenate([pts, pts[:1]], axis=0)
    if pts.shape[0] == 1:
        return np.repeat(pts, seq_len, axis=0).astype(np.float32)

    diffs = pts[1:] - pts[:-1]
    seg = np.linalg.norm(diffs, axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    total = float(s[-1])
    if total <= 1e-8:
        out = np.zeros((seq_len, 2), dtype=np.float32)
        out[: min(len(pts), seq_len)] = pts[: min(len(pts), seq_len)]
        return out

    t = np.linspace(0.0, total, num=seq_len, dtype=np.float32)
    idx = np.searchsorted(s, t, side="right") - 1
    idx = np.clip(idx, 0, len(pts) - 2)
    t0 = s[idx]
    t1 = s[idx + 1]
    alpha = (t - t0) / np.maximum(t1 - t0, 1e-8)
    out = pts[idx] + (pts[idx + 1] - pts[idx]) * alpha[:, None]
    return out.astype(np.float32)


def transform_shape_coords(
    coords: np.ndarray,
    rotate_k: int = 0,
    scale: float = 1.0,
) -> np.ndarray:
    pts = np.asarray(coords, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0:
        return np.zeros((2, 2), dtype=np.float32)
    center = np.mean(pts, axis=0, keepdims=True)
    out = (pts - center) * float(scale)
    rk = int(rotate_k) % 4
    if rk:
        angle = rk * (np.pi / 2.0)
        rot = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
            dtype=np.float32,
        )
        out = out @ rot.T
    return (out + center).astype(np.float32)


def prepare_poly2vec_batch(
    coords_list: Sequence[np.ndarray],
    max_len: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    padded = []
    lengths = []
    for coords in coords_list:
        pts = normalize_shape_coords(coords)
        length = int(min(max(pts.shape[0], 2), max_len))
        pts = pts[:length]
        if pts.shape[0] < max_len:
            pad = np.zeros((max_len - pts.shape[0], 2), dtype=np.float32)
            pts = np.concatenate([pts, pad], axis=0)
        padded.append(pts.astype(np.float32))
        lengths.append(length)
    x = torch.from_numpy(np.stack(padded, axis=0))
    l = torch.from_numpy(np.asarray(lengths, dtype=np.int64))
    return x, l


def encode_mixed_poly2vec(
    model,
    coords_list: Sequence[np.ndarray],
    geom_types: Sequence[str],
    device: torch.device | str,
    max_len: int = 128,
):
    device = torch.device(device)
    if len(coords_list) != len(geom_types):
        raise ValueError("coords_list and geom_types must have the same length")
    if len(coords_list) == 0:
        d_out = int(getattr(getattr(model, "args", None), "d_out", 128))
        return torch.zeros((0, d_out), device=device)

    index_chunks = []
    emb_chunks = []
    for dataset_type in ("polygons", "polylines", "points"):
        sel = [i for i, gt in enumerate(geom_types) if map_geom_type(gt) == dataset_type]
        if not sel:
            continue
        batch_coords = [coords_list[i] for i in sel]
        x, lengths = prepare_poly2vec_batch(batch_coords, max_len=max_len)
        x = x.to(device)
        lengths = lengths.to(device)
        z = model.encode(x, lengths, dataset_type=dataset_type)
        if z.ndim == 1:
            z = z.unsqueeze(0)
        emb_chunks.append(z)
        index_chunks.append(torch.tensor(sel, dtype=torch.long, device=device))

    if not emb_chunks:
        d_out = int(getattr(getattr(model, "args", None), "d_out", 128))
        return torch.zeros((0, d_out), device=device)

    indices = torch.cat(index_chunks, dim=0)
    embs = torch.cat(emb_chunks, dim=0)
    order = torch.argsort(indices)
    return embs[order]


def coords_and_types_from_items(items: Iterable[dict]) -> tuple[list[np.ndarray], list[str]]:
    coords_list = []
    geom_types = []
    for item in items:
        coords_list.append(np.asarray(item.get("coords", []), dtype=np.float32))
        geom_types.append(str(item.get("type", "polygon")))
    return coords_list, geom_types
