from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

from model.shape_autoencoder import LightShapeAutoencoder64
from utils.data_processing import GeometryProcessor


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BATCH_SIZE = 256
DEFAULT_IMG_SIZE = 64
SHAPE_CACHE_VERSION = "v1"


def _ensure_unique_ids(ids: list[str], label: str) -> None:
    if len(ids) != len(set(ids)):
        raise ValueError(f"{label} contains duplicate object ids")


def _validate_normalized_locations(locs: np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(locs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{label} must have shape (N, 2), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite coordinates")
    if arr.size > 0 and ((arr < -1e-6).any() or (arr > 1.0 + 1e-6).any()):
        raise ValueError(f"{label} must be normalized to [0, 1]")
    return arr


def _validate_shape_embeddings(shapes: np.ndarray, expected_len: int, label: str) -> np.ndarray:
    arr = np.asarray(shapes, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{label} must have shape (N, d), got {arr.shape}")
    if arr.shape[0] != expected_len:
        raise ValueError(f"{label} length mismatch: expected {expected_len}, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite values")
    return arr


def _stable_cache_token(*parts: object) -> str:
    payload = json.dumps(parts, sort_keys=True, ensure_ascii=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _shape_cache_path(
    shape_dir: Path,
    *,
    split: str | Sequence[str],
    limit: int | None,
    shape_types: Sequence[str],
    bounds: tuple[float, float, float, float],
    weights_path: str | Path | None,
) -> Path:
    split_names = _resolve_splits(split)
    resolved_weights = str(resolve_shape_weights_path(weights_path).resolve()) if weights_path is not None else "default"
    token = _stable_cache_token(
        SHAPE_CACHE_VERSION,
        str(shape_dir.resolve()),
        list(split_names),
        int(limit) if limit is not None else None,
        sorted(str(t) for t in shape_types),
        [round(float(v), 9) for v in bounds],
        resolved_weights,
    )
    return shape_dir / ".cache" / f"shape_bundle_{token}.npz"


def _load_cached_shape_bundle(cache_path: Path) -> dict[str, object] | None:
    if not cache_path.exists():
        return None
    payload = np.load(cache_path, allow_pickle=False)
    return {
        "shape_ids": [str(x) for x in payload["shape_ids"].tolist()],
        "shape_locs": payload["shape_locs"].astype(np.float32, copy=False),
        "poly_bounds": [tuple(map(float, row)) for row in payload["poly_bounds"].tolist()],
        "shapes": payload["shapes"].astype(np.float32, copy=False),
    }


def _save_cached_shape_bundle(
    cache_path: Path,
    *,
    shape_ids: Sequence[str],
    shape_locs: np.ndarray,
    poly_bounds: Sequence[tuple[float, float, float, float]],
    shapes: np.ndarray,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    max_id_len = max((len(str(obj_id)) for obj_id in shape_ids), default=1)
    np.savez_compressed(
        cache_path,
        shape_ids=np.asarray(shape_ids, dtype=f"<U{max_id_len}"),
        shape_locs=np.asarray(shape_locs, dtype=np.float32),
        poly_bounds=np.asarray(poly_bounds, dtype=np.float32),
        shapes=np.asarray(shapes, dtype=np.float32),
    )


def _unwrap_state_dict(payload):
    if isinstance(payload, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = payload.get(key)
            if isinstance(value, dict):
                return value
    return payload


def _infer_latent_dim(state_dict: dict[str, torch.Tensor]) -> int:
    for key, value in state_dict.items():
        if key.startswith("encoder") and key.endswith("weight") and getattr(value, "ndim", 0) == 2:
            return int(value.shape[0])
    decoder_weight = state_dict.get("decoder.0.weight")
    if decoder_weight is not None and getattr(decoder_weight, "ndim", 0) == 2:
        return int(decoder_weight.shape[1])
    return 128


def resolve_shape_weights_path(weights_path: str | Path | None = None) -> Path:
    if weights_path is not None:
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(f"Shape weights not found: {path}")
        return path

    candidates = [
        ROOT / "outputs" / "checkpoints" / "osm_ny" / "dae" / "shape_autoencoder_best.pth",
        ROOT / "outputs" / "checkpoints" / "osm_sg" / "dae" / "shape_autoencoder_best.pth",
        ROOT / "outputs" / "checkpoints" / "osm_ny" / "dae" / "final_model.pth",
        ROOT / "outputs" / "checkpoints" / "osm_sg" / "dae" / "final_model.pth",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("No usable shape encoder weights were found under outputs/.")


def load_shape_embedding_model(
    weights_path: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> tuple[LightShapeAutoencoder64, Path]:
    resolved = resolve_shape_weights_path(weights_path)
    state = torch.load(resolved, map_location=device)
    state = _unwrap_state_dict(state)
    latent_dim = _infer_latent_dim(state)
    model = LightShapeAutoencoder64(latent_dim=latent_dim)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model, resolved


def _iter_jsonl(path: Path, limit: int | None = None) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _resolve_splits(split: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(split, str):
        if split.strip().lower() == "all":
            return ("train", "val", "test")
        return (split,)
    return tuple(str(item) for item in split)


def _resolve_split_paths(data_dir: Path, split: str | Sequence[str]) -> tuple[Path, ...]:
    paths = []
    for split_name in _resolve_splits(split):
        data_path = data_dir / f"{split_name}.jsonl"
        if not data_path.exists():
            raise FileNotFoundError(f"Dataset split not found: {data_path}")
        paths.append(data_path)
    return tuple(paths)


def _iter_jsonl_paths(paths: Sequence[Path], limit: int | None = None) -> Iterable[dict]:
    seen = 0
    for path in paths:
        for obj in _iter_jsonl(path):
            if limit is not None and seen >= limit:
                return
            yield obj
            seen += 1


def _compute_bounds(data_paths: Path | Sequence[Path], limit: int | None) -> tuple[float, float, float, float]:
    if isinstance(data_paths, Path):
        paths = (data_paths,)
    else:
        paths = tuple(data_paths)
    min_x = float("inf")
    min_y = float("inf")
    max_x = float("-inf")
    max_y = float("-inf")
    found = False

    for obj in _iter_jsonl_paths(paths, limit=limit):
        bbox = obj.get("bbox")
        if bbox and len(bbox) == 4:
            bx0, by0, bx1, by1 = bbox
        else:
            cx, cy = obj["centroid"]
            bx0 = bx1 = cx
            by0 = by1 = cy
        min_x = min(min_x, float(bx0))
        min_y = min(min_y, float(by0))
        max_x = max(max_x, float(bx1))
        max_y = max(max_y, float(by1))
        found = True

    if not found:
        joined = ", ".join(str(path) for path in paths)
        raise ValueError(f"No usable records were found in {joined}")
    return min_x, min_y, max_x, max_y


def _normalize_xy(x: float, y: float, bounds: tuple[float, float, float, float]) -> tuple[float, float]:
    min_x, min_y, max_x, max_y = bounds
    nx = (float(x) - min_x) / max(max_x - min_x, 1e-9)
    ny = (float(y) - min_y) / max(max_y - min_y, 1e-9)
    return float(np.clip(nx, 0.0, 1.0)), float(np.clip(ny, 0.0, 1.0))


def _normalize_bbox(bbox: list[float] | tuple[float, float, float, float], bounds: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x0, y0 = _normalize_xy(float(bbox[0]), float(bbox[1]), bounds)
    x1, y1 = _normalize_xy(float(bbox[2]), float(bbox[3]), bounds)
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _encode_image_batch(model: LightShapeAutoencoder64, images: list[np.ndarray], device: str | torch.device) -> np.ndarray:
    batch = np.asarray(images, dtype=np.float32)
    if batch.ndim == 3:
        batch = batch[:, None, :, :]
    tensor = torch.from_numpy(batch).to(device)
    with torch.no_grad():
        embeddings = model.encode(tensor).cpu().numpy().astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / (norms + 1e-9)


def load_experiment_dataset(
    data_dir: str | Path,
    *,
    split: str | Sequence[str] = "train",
    limit: int | None = None,
    device: str | torch.device = "cpu",
    weights_path: str | Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    bounds: tuple[float, float, float, float] | None = None,
    allowed_types: set[str] | None = None,
    encode_shapes: bool = True,
) -> tuple[list[str], np.ndarray, list[tuple[float, float, float, float]], np.ndarray, tuple[float, float, float, float]]:
    data_dir = Path(data_dir)
    split_names = _resolve_splits(split)
    data_paths = _resolve_split_paths(data_dir, split_names)
    dataset_label = f"{data_dir}[{','.join(split_names)}]"

    stats_path = data_dir / "global_stats.json"
    global_stats = json.loads(stats_path.read_text()) if stats_path.exists() else None
    bounds = bounds or _compute_bounds(data_paths, limit=limit)
    model = None
    processor = None
    if encode_shapes:
        model, _ = load_shape_embedding_model(weights_path=weights_path, device=device)
        processor = GeometryProcessor(img_size=DEFAULT_IMG_SIZE, global_stats=global_stats)

    ids: list[str] = []
    norm_locs: list[list[float]] = []
    poly_bounds: list[tuple[float, float, float, float]] = []
    images: list[np.ndarray] = []
    shape_batches: list[np.ndarray] = []

    for obj in _iter_jsonl_paths(data_paths, limit=limit):
        if allowed_types is not None and obj.get("type") not in allowed_types:
            continue
        obj_id = str(obj.get("id", f"item_{len(ids)}"))
        bbox = obj.get("bbox")
        cx, cy = obj["centroid"]
        ids.append(obj_id)
        norm_locs.append(list(_normalize_xy(cx, cy, bounds)))
        if bbox and len(bbox) == 4:
            poly_bounds.append(_normalize_bbox(bbox, bounds))
        else:
            nx, ny = norm_locs[-1]
            poly_bounds.append((nx, ny, nx, ny))

        if encode_shapes:
            processed = processor.process_geometry(obj, apply_pca=True, apply_rotation=False)
            image = processed["image"].astype(np.float32)
            images.append(image)
            if len(images) >= batch_size:
                shape_batches.append(_encode_image_batch(model, images, device))
                images = []

    if encode_shapes and images:
        shape_batches.append(_encode_image_batch(model, images, device))

    if shape_batches:
        shapes = np.concatenate(shape_batches, axis=0)
    else:
        latent_dim = int(getattr(model, "latent_dim", 0)) if model is not None else 0
        shapes = np.empty((0, latent_dim), dtype=np.float32)
    _ensure_unique_ids(ids, dataset_label)
    norm_locs_arr = _validate_normalized_locations(np.asarray(norm_locs, dtype=np.float32), f"{dataset_label} normalized locations")
    if len(poly_bounds) != len(ids):
        raise ValueError(f"{dataset_label} polygon bounds length mismatch")
    if encode_shapes:
        shapes = _validate_shape_embeddings(shapes, len(ids), f"{dataset_label} shape embeddings")
    return ids, norm_locs_arr, poly_bounds, shapes, bounds


def load_named_experiment_dataset(
    dataset_name: str,
    *,
    limit: int | None = None,
    device: str | torch.device = "cpu",
    weights_path: str | Path | None = None,
    split: str | Sequence[str] = "train",
) -> tuple[list[str], np.ndarray, list[tuple[float, float, float, float]], np.ndarray, tuple[float, float, float, float]]:
    aliases = {
        "OSM-NY": ROOT / "data" / "newyork_nonpoint",
        "New York": ROOT / "data" / "newyork_nonpoint",
        "OSM-SG": ROOT / "data" / "singapore_nonpoint",
        "Singapore": ROOT / "data" / "singapore_nonpoint",
    }
    data_dir = aliases.get(dataset_name)
    if data_dir is None:
        raise ValueError(f"Unsupported dataset name: {dataset_name}")
    return load_experiment_dataset(
        data_dir,
        split=split,
        limit=limit,
        device=device,
        weights_path=weights_path,
    )


def load_named_geoshape_dataset(
    dataset_name: str,
    *,
    limit: int | None = None,
    device: str | torch.device = "cpu",
    weights_path: str | Path | None = None,
    split: str | Sequence[str] = "train",
) -> tuple[list[str], np.ndarray, list[tuple[float, float, float, float]], np.ndarray]:
    ids, norm_locs, poly_bounds, shapes, _ = load_named_experiment_dataset(
        dataset_name,
        limit=limit,
        device=device,
        weights_path=weights_path,
        split=split,
    )
    return ids, norm_locs, poly_bounds, shapes


def load_named_joint_query_dataset(
    dataset_name: str,
    *,
    limit: int | None = None,
    device: str | torch.device = "cpu",
    weights_path: str | Path | None = None,
    split: str | Sequence[str] = "train",
) -> dict[str, object]:
    cfg = resolve_named_joint_query_config(dataset_name)
    return load_joint_query_dataset(
        cfg["full_dir"],
        cfg["shape_dir"],
        shape_types=cfg["shape_types"],
        limit=limit,
        device=device,
        weights_path=weights_path,
        split=split,
    )


def resolve_named_joint_query_config(dataset_name: str) -> dict[str, object]:
    configs = {
        "OSM-NY": {
            "full_dir": ROOT / "data" / "newyork_nonpoint",
            "shape_dir": ROOT / "data" / "newyork_nonpoint",
            "shape_types": {"polygon", "polyline"},
        },
        "New York": {
            "full_dir": ROOT / "data" / "newyork_nonpoint",
            "shape_dir": ROOT / "data" / "newyork_nonpoint",
            "shape_types": {"polygon", "polyline"},
        },
        "OSM-SG": {
            "full_dir": ROOT / "data" / "singapore_nonpoint",
            "shape_dir": ROOT / "data" / "singapore_nonpoint",
            "shape_types": {"polygon", "polyline"},
        },
        "Singapore": {
            "full_dir": ROOT / "data" / "singapore_nonpoint",
            "shape_dir": ROOT / "data" / "singapore_nonpoint",
            "shape_types": {"polygon", "polyline"},
        },
    }
    cfg = configs.get(dataset_name)
    if cfg is None:
        raise ValueError(f"Unsupported dataset name: {dataset_name}")
    return cfg


def load_joint_query_dataset(
    full_dir: str | Path,
    shape_dir: str | Path,
    *,
    shape_types: set[str] | Sequence[str],
    limit: int | None = None,
    device: str | torch.device = "cpu",
    weights_path: str | Path | None = None,
    split: str | Sequence[str] = "train",
) -> dict[str, object]:
    full_dir = Path(full_dir)
    shape_dir = Path(shape_dir)
    shape_types = tuple(sorted(str(t) for t in shape_types))

    full_paths = _resolve_split_paths(full_dir, split)
    bounds = _compute_bounds(full_paths, limit=limit)

    all_ids, all_locs, all_poly_bounds, _, _ = load_experiment_dataset(
        full_dir,
        split=split,
        limit=limit,
        device=device,
        bounds=bounds,
        encode_shapes=False,
    )
    shape_cache_path = _shape_cache_path(
        shape_dir,
        split=split,
        limit=limit,
        shape_types=shape_types,
        bounds=bounds,
        weights_path=weights_path,
    )
    cached_shape_bundle = _load_cached_shape_bundle(shape_cache_path)
    if cached_shape_bundle is not None:
        shape_ids = cached_shape_bundle["shape_ids"]
        shape_locs = cached_shape_bundle["shape_locs"]
        poly_bounds = cached_shape_bundle["poly_bounds"]
        shapes = cached_shape_bundle["shapes"]
    else:
        shape_ids, shape_locs, poly_bounds, shapes, _ = load_experiment_dataset(
            shape_dir,
            split=split,
            limit=limit,
            device=device,
            weights_path=weights_path,
            bounds=bounds,
            allowed_types=set(shape_types),
            encode_shapes=True,
        )
        _save_cached_shape_bundle(
            shape_cache_path,
            shape_ids=shape_ids,
            shape_locs=shape_locs,
            poly_bounds=poly_bounds,
            shapes=shapes,
        )
    all_id_set = set(all_ids)
    missing_shape_ids = [obj_id for obj_id in shape_ids if obj_id not in all_id_set]
    if missing_shape_ids:
        raise ValueError(
            "shape subset is not aligned with the full object corpus; "
            f"first missing id: {missing_shape_ids[0]}"
        )
    return {
        "shape_ids": shape_ids,
        "shape_locs": shape_locs,
        "poly_bounds": poly_bounds,
        "shapes": shapes,
        "all_ids": all_ids,
        "all_locs": all_locs,
        "all_poly_bounds": all_poly_bounds,
        "bounds": bounds,
    }
