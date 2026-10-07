#!/usr/bin/env python3
"""Download and convert HydroLAKES polygons to LESA JSONL.

HydroLAKES is a global lake/water-body polygon dataset. This adapter
keeps the same schema used by the existing LESA data loaders:

    {"id", "type", "coords", "bbox", "centroid", "tags"}

The converter uses stable hash sampling to produce a reproducible subset, or
keeps all valid records when ``--max-records`` is set to 0 or lower, followed by a
stable 70/15/15 train/validation/test split. Coordinates are projected from
EPSG:4326 to EPSG:6933 before writing so that the geometry is represented in a
global metric equal-area CRS rather than longitude/latitude degrees.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

try:
    from pyproj import Transformer
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.geometry.base import BaseGeometry
    from shapely.ops import transform as shapely_transform
except ImportError as exc:  # Keep argparse --help usable before optional GIS deps are installed.
    Transformer = None  # type: ignore[assignment]
    MultiPolygon = Polygon = None  # type: ignore[assignment]
    BaseGeometry = object  # type: ignore[assignment]
    shapely_transform = None  # type: ignore[assignment]
    _GEOSPATIAL_IMPORT_ERROR: ImportError | None = exc
else:
    _GEOSPATIAL_IMPORT_ERROR = None


ROOT = Path(__file__).resolve().parents[1]
HYDROLAKES_URL = "https://data.hydrosheds.org/file/hydrolakes/HydroLAKES_polys_v10_shp.zip"
SPLITS = (("train", 0.70), ("val", 0.15), ("test", 0.15))


def require_geospatial_dependencies() -> None:
    if _GEOSPATIAL_IMPORT_ERROR is not None:
        raise ImportError(
            "HydroLAKES preparation requires pyproj and shapely. "
            "Install the artifact dependencies with `pip install -r requirements.txt`."
        ) from _GEOSPATIAL_IMPORT_ERROR


def stable_unit_interval(key: str, seed: int, *, namespace: str) -> float:
    digest = hashlib.sha1(f"{namespace}:{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def split_for_id(object_id: str, seed: int) -> str:
    value = stable_unit_interval(object_id, seed, namespace="split")
    if value < SPLITS[0][1]:
        return "train"
    if value < SPLITS[0][1] + SPLITS[1][1]:
        return "val"
    return "test"


def download_url(url: str, output_path: Path, *, overwrite: bool = False) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        return output_path
    tmp_path = output_path.with_suffix(output_path.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, 5):
        tmp_path.unlink(missing_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "LESA-HydroLAKES-adapter/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=180) as response, tmp_path.open("wb") as out:
                total = response.headers.get("Content-Length")
                total_int = int(total) if total and total.isdigit() else None
                seen = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    seen += len(chunk)
                    if total_int:
                        pct = 100.0 * seen / max(total_int, 1)
                        print(f"\rDownloading {output_path.name}: {pct:5.1f}%", end="", file=sys.stderr)
                if total_int:
                    print(file=sys.stderr)
            tmp_path.replace(output_path)
            return output_path
        except Exception as exc:
            last_error = exc
            wait_s = min(60, 5 * attempt)
            print(f"Download failed on attempt {attempt}/4: {exc}; retrying in {wait_s}s", file=sys.stderr)
            time.sleep(wait_s)
    tmp_path.unlink(missing_ok=True)
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Download failed without an exception: {url}")


def find_shp_member(zip_path: Path) -> str:
    with zipfile.ZipFile(zip_path) as zf:
        shp_members = [name for name in zf.namelist() if name.lower().endswith(".shp")]
    if not shp_members:
        raise FileNotFoundError(f"No .shp member found in {zip_path}")
    preferred = [name for name in shp_members if "hydrolakes" in name.lower() and "poly" in name.lower()]
    return preferred[0] if preferred else shp_members[0]


def largest_polygon(geom: BaseGeometry) -> Polygon | None:
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom if geom.area > 0 else None
    if isinstance(geom, MultiPolygon):
        polygons = [part for part in geom.geoms if not part.is_empty and part.area > 0]
        if not polygons:
            return None
        return max(polygons, key=lambda part: part.area)
    return None


def thin_ring(coords: list[tuple[float, float]], max_vertices: int) -> list[tuple[float, float]]:
    if max_vertices <= 0 or len(coords) <= max_vertices:
        return coords
    closed = coords[0] == coords[-1]
    core = coords[:-1] if closed else coords
    if len(core) <= max_vertices - int(closed):
        return coords
    keep = max_vertices - 1 if closed else max_vertices
    # Evenly preserve boundary coverage without introducing stochasticity.
    idxs = sorted({round(i * (len(core) - 1) / max(keep - 1, 1)) for i in range(keep)})
    thinned = [core[int(i)] for i in idxs]
    if closed:
        thinned.append(thinned[0])
    return thinned


def round_pair(x: float, y: float, digits: int) -> list[float]:
    return [round(float(x), digits), round(float(y), digits)]


def clean_tag_value(value):
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def record_from_row(row, transformer: Transformer, *, coord_digits: int, max_vertices: int) -> dict[str, Any] | None:
    geom = largest_polygon(row.geometry)
    if geom is None:
        return None
    geom = shapely_transform(transformer.transform, geom)
    geom = largest_polygon(geom)
    if geom is None:
        return None
    coords_raw = list(geom.exterior.coords)
    coords_raw = thin_ring(coords_raw, max_vertices)
    if len(coords_raw) < 4:
        return None
    coords = [round_pair(x, y, coord_digits) for x, y in coords_raw]
    centroid = geom.centroid
    min_x, min_y, max_x, max_y = geom.bounds
    hylak_id = getattr(row, "Hylak_id", None)
    object_id = f"hydrolake_{int(hylak_id)}" if hylak_id is not None else f"hydrolake_{getattr(row, 'Index')}"
    lake_area = clean_tag_value(getattr(row, "Lake_area", None))
    tags = {
        "source": "HydroLAKES",
        "hylak_id": int(hylak_id) if hylak_id is not None else None,
        "lake_name": clean_tag_value(getattr(row, "Lake_name", None)),
        "country": clean_tag_value(getattr(row, "Country", None)),
        "continent": clean_tag_value(getattr(row, "Continent", None)),
        "lake_area": float(lake_area) if lake_area is not None else None,
    }
    return {
        "id": object_id,
        "type": "polygon",
        "coords": coords,
        "bbox": [round(float(min_x), coord_digits), round(float(min_y), coord_digits), round(float(max_x), coord_digits), round(float(max_y), coord_digits)],
        "centroid": round_pair(centroid.x, centroid.y, coord_digits),
        "tags": tags,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare a reproducible HydroLAKES subset for LESA.")
    p.add_argument("--url", default=HYDROLAKES_URL)
    p.add_argument("--raw-dir", type=Path, default=ROOT / "data_raw" / "hydrolakes")
    p.add_argument("--output-dir", type=Path, default=ROOT / "data" / "hydrolakes_1000000")
    p.add_argument("--max-records", type=int, default=1_000_000, help="Maximum records to keep; use 0 or a negative value for the full valid corpus.")
    p.add_argument("--chunk-size", type=int, default=50_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--coord-digits", type=int, default=3)
    p.add_argument("--max-vertices", type=int, default=256)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    require_geospatial_dependencies()
    try:
        import pyogrio
    except ImportError as exc:
        raise ImportError(
            "HydroLAKES preparation requires pyogrio. "
            "Install the artifact dependencies with `pip install -r requirements.txt`."
        ) from exc
    args.output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = args.raw_dir / "HydroLAKES_polys_v10_shp.zip"
    download_url(args.url, zip_path, overwrite=False)
    shp_member = find_shp_member(zip_path)
    vsi_path = f"/vsizip/{zip_path.resolve()}/{shp_member}"
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)
    max_records = int(args.max_records)
    keep_all = max_records <= 0

    heap: list[tuple[float, str, str, dict[str, Any]]] = []
    seen = 0
    selected_attempts = 0
    skipped = 0
    offset = 0
    columns = ["Hylak_id", "Lake_name", "Country", "Continent", "Lake_area"]

    while True:
        gdf = pyogrio.read_dataframe(
            vsi_path,
            columns=columns,
            skip_features=offset,
            max_features=int(args.chunk_size),
        )
        if gdf.empty:
            break
        for row in gdf.itertuples():
            seen += 1
            hylak_id = getattr(row, "Hylak_id", None)
            object_key = str(int(hylak_id)) if hylak_id is not None else str(seen)
            priority = stable_unit_interval(object_key, int(args.seed), namespace="sample")
            # Keep the smallest priorities via a max-heap implemented with negative keys.
            if not keep_all and len(heap) >= max_records and priority >= -heap[0][0]:
                continue
            record = record_from_row(
                row,
                transformer,
                coord_digits=int(args.coord_digits),
                max_vertices=int(args.max_vertices),
            )
            if record is None:
                skipped += 1
                continue
            split_name = split_for_id(str(record["id"]), int(args.seed))
            selected_attempts += 1
            item = (-priority, str(record["id"]), split_name, record)
            if keep_all or len(heap) < max_records:
                heapq.heappush(heap, item)
            else:
                heapq.heapreplace(heap, item)
        offset += len(gdf)
        print(f"processed={seen} selected={len(heap)} skipped={skipped}", file=sys.stderr)

    if not heap:
        raise RuntimeError("No HydroLAKES records were selected.")
    if not keep_all and len(heap) < max_records:
        print(f"Warning: selected only {len(heap)} records (< max_records={args.max_records})", file=sys.stderr)

    split_rows = {name: [] for name, _ in SPLITS}
    for _, _, split_name, record in heap:
        split_rows[split_name].append(record)
    for split_name in split_rows:
        split_rows[split_name].sort(key=lambda rec: str(rec["id"]))

    for split_name, rows in split_rows.items():
        path = args.output_dir / f"{split_name}.jsonl"
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite {path}; pass --overwrite to replace it.")
        with path.open("w", encoding="utf-8") as f:
            for record in rows:
                f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    counts = {split: len(rows) for split, rows in split_rows.items()}
    total_vertices = sum(len(rec["coords"]) for rows in split_rows.values() for rec in rows)
    total_records = sum(counts.values())
    manifest = {
        "dataset": "hydrolakes",
        "source_url": args.url,
        "source_crs": "EPSG:4326",
        "target_crs": "EPSG:6933",
        "split_policy": "stable SHA1 hash over object id",
        "sample_policy": "full valid corpus" if keep_all else "stable SHA1 hash sample over HydroLAKES ids",
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "seed": int(args.seed),
        "counts": {**counts, "skipped": int(skipped), "source_seen": int(seen), "selected_attempts": int(selected_attempts)},
        "max_records": None if keep_all else max_records,
        "max_vertices": int(args.max_vertices),
        "avg_vertices": float(total_vertices / max(total_records, 1)),
        "shp_member": shp_member,
    }
    (args.output_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
