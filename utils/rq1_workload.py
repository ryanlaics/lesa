from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np


def bucket_for_radius(radius: float, bins: list[float]) -> str:
    for lo, hi in zip(bins[:-1], bins[1:]):
        if lo <= radius <= hi:
            return f"[{lo:.2f},{hi:.2f}]"
    return f"[{bins[-2]:.2f},{bins[-1]:.2f}]"


def bucket_label(lo: float, hi: float) -> str:
    return f"[{float(lo):.2f},{float(hi):.2f}]"


def default_mixed_regime_bucket_specs() -> list[dict]:
    return [
        {"lo": 0.005, "hi": 0.02, "count": 500, "loc_density_quantile_max": 0.2},
        {"lo": 0.03, "hi": 0.05, "count": 500},
    ]


def parse_bucket_specs_json(raw: str | None) -> list[dict]:
    if not raw:
        return default_mixed_regime_bucket_specs()
    parsed = json.loads(raw)
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("--bucket-specs-json must decode to a non-empty list")
    bucket_specs: list[dict] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            raise ValueError(f"Bucket spec at index {idx} must be a dict")
        lo = float(item["lo"])
        hi = float(item["hi"])
        count = int(item["count"])
        if lo <= 0 or hi <= lo or count <= 0:
            raise ValueError(f"Invalid bucket spec at index {idx}: {item}")
        spec = {"lo": lo, "hi": hi, "count": count}
        if "loc_density_quantile_min" in item:
            spec["loc_density_quantile_min"] = float(item["loc_density_quantile_min"])
        if "loc_density_quantile_max" in item:
            spec["loc_density_quantile_max"] = float(item["loc_density_quantile_max"])
        bucket_specs.append(spec)
    return bucket_specs


def _manifest_entry(geo_system, *, query_idx: int, shape_idx: int, loc_idx: int, radius: float, bucket: str) -> dict:
    cx, cy = geo_system.all_locs[int(loc_idx)]
    shape_id = str(geo_system.ids[int(shape_idx)])
    loc_id = str(geo_system.all_ids[int(loc_idx)])
    return {
        "query_idx": int(query_idx),
        "shape_idx": int(shape_idx),
        "shape_id": shape_id,
        "loc_idx": int(loc_idx),
        "loc_id": loc_id,
        "center_x": float(cx),
        "center_y": float(cy),
        "radius": float(radius),
        "bucket": str(bucket),
    }


def generate_uniform_query_manifest(
    geo_system,
    *,
    num_queries: int,
    seed: int,
    radius_lo: float = 0.01,
    radius_hi: float = 0.10,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    shape_indices = rng.choice(len(geo_system.shapes), size=num_queries, replace=True)
    loc_indices = rng.choice(len(geo_system.all_locs), size=num_queries, replace=True)
    radii = rng.uniform(radius_lo, radius_hi, size=num_queries).astype(np.float32)
    return [
        _manifest_entry(
            geo_system,
            query_idx=i,
            shape_idx=int(shape_idx),
            loc_idx=int(loc_idx),
            radius=float(radius),
            bucket="uniform",
        )
        for i, (shape_idx, loc_idx, radius) in enumerate(zip(shape_indices, loc_indices, radii))
    ]


def generate_mixed_regime_queries(geo_system, bucket_specs: Iterable[dict], seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    entries: list[dict] = []
    query_idx = 0
    locs = geo_system.all_locs
    x_idx = np.clip((locs[:, 0] * 100).astype(int), 0, 99)
    y_idx = np.clip((locs[:, 1] * 100).astype(int), 0, 99)
    anchor_densities = geo_system.density_grid[x_idx, y_idx].astype(np.float64)
    for bucket_idx, spec in enumerate(bucket_specs):
        lo = float(spec["lo"])
        hi = float(spec["hi"])
        count = int(spec["count"])
        shape_indices = rng.choice(len(geo_system.shapes), size=count, replace=True)
        candidate_loc_indices = np.arange(len(geo_system.all_locs), dtype=np.int32)
        if "loc_density_quantile_min" in spec:
            qmin = float(spec["loc_density_quantile_min"])
            thr_min = np.quantile(anchor_densities, qmin)
            candidate_loc_indices = candidate_loc_indices[anchor_densities >= thr_min]
        if "loc_density_quantile_max" in spec:
            qmax = float(spec["loc_density_quantile_max"])
            thr_max = np.quantile(anchor_densities, qmax)
            candidate_loc_indices = candidate_loc_indices[anchor_densities <= thr_max]
        if len(candidate_loc_indices) == 0:
            raise ValueError(f"No candidate anchors remain for bucket spec: {spec}")
        loc_indices = rng.choice(candidate_loc_indices, size=count, replace=True)
        radii = rng.uniform(lo, hi, size=count).astype(np.float32)
        bucket = bucket_label(lo, hi)
        for shape_idx, loc_idx, radius in zip(shape_indices, loc_indices, radii):
            entries.append(
                _manifest_entry(
                    geo_system,
                    query_idx=query_idx,
                    shape_idx=int(shape_idx),
                    loc_idx=int(loc_idx),
                    radius=float(radius),
                    bucket=bucket,
                )
            )
            query_idx += 1
    return entries


def save_workload_manifest(path: str | Path, queries: list[dict], metadata: dict | None = None) -> None:
    payload = {
        "metadata": metadata or {},
        "queries": queries,
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_workload_manifest(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return {"metadata": {}, "queries": payload}
    if not isinstance(payload, dict) or "queries" not in payload:
        raise ValueError(f"Invalid workload manifest: {path}")
    return payload


def materialize_queries_from_manifest(geo_system, manifest_rows: Iterable[dict], *, allow_missing: bool = False) -> tuple[list[dict], list[dict]]:
    shape_id_to_idx = {str(geo_system.ids[i]): int(i) for i in range(len(geo_system.ids))}
    loc_id_to_idx = {str(geo_system.all_ids[i]): int(i) for i in range(len(geo_system.all_ids))}

    queries: list[dict] = []
    kept_rows: list[dict] = []
    for row in manifest_rows:
        shape_id = str(row.get("shape_id", ""))
        loc_id = str(row.get("loc_id", ""))
        if shape_id in shape_id_to_idx and loc_id in loc_id_to_idx:
            shape_idx = shape_id_to_idx[shape_id]
            loc_idx = loc_id_to_idx[loc_id]
        else:
            shape_idx = int(row["shape_idx"])
            loc_idx = int(row["loc_idx"])
            if shape_idx >= len(geo_system.shapes) or loc_idx >= len(geo_system.all_locs):
                if allow_missing:
                    continue
                raise ValueError(f"Manifest query not valid for this corpus: {row}")
        radius = float(row["radius"])
        cx, cy = geo_system.all_locs[int(loc_idx)]
        rect = (
            max(0.0, float(cx) - radius),
            max(0.0, float(cy) - radius),
            min(1.0, float(cx) + radius),
            min(1.0, float(cy) + radius),
        )
        queries.append(
            {
                "query_idx": int(row.get("query_idx", len(queries))),
                "shape": geo_system.shapes[int(shape_idx)],
                "rect": rect,
                "radius": radius,
                "center": (float(cx), float(cy)),
                "bucket": str(row.get("bucket", "unknown")),
                "shape_idx": int(shape_idx),
                "loc_idx": int(loc_idx),
                "shape_id": str(geo_system.ids[int(shape_idx)]),
                "loc_id": str(geo_system.all_ids[int(loc_idx)]),
            }
        )
        kept_rows.append(dict(row))
    return queries, kept_rows
