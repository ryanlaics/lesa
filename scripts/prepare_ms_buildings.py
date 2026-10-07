#!/usr/bin/env python3
"""Convert Microsoft US Building Footprints to projected LESA JSONL."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Iterator
from pyproj import Transformer
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform
ROOT = Path(__file__).resolve().parents[1]
MS_README_URL = "https://raw.githubusercontent.com/Microsoft/USBuildingFootprints/master/README.md"
SPLITS = (("train", 0.70), ("val", 0.15), ("test", 0.15))

def normalize_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())

def open_url_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "LESA-data-adapter/1.0"})
    with urllib.request.urlopen(req, timeout=60) as response:
        return response.read().decode("utf-8", errors="replace")

def download_url(url: str, output_path: Path, *, overwrite: bool = False) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        return output_path
    tmp_path = output_path.with_suffix(output_path.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, 5):
        tmp_path.unlink(missing_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "LESA-data-adapter/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=120) as response, tmp_path.open("wb") as out:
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
            print(f"Download failed for {output_path.name} on attempt {attempt}/4: {exc}; retrying in {wait_s}s", file=sys.stderr)
            time.sleep(wait_s)
    tmp_path.unlink(missing_ok=True)
    if last_error is not None:
        raise last_error
    tmp_path.replace(output_path)
    return output_path

def split_for_id(object_id: str, seed: int) -> str:
    digest = hashlib.sha1(f"{seed}:{object_id}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / float(1 << 64)
    if value < SPLITS[0][1]:
        return "train"
    if value < SPLITS[0][1] + SPLITS[1][1]:
        return "val"
    return "test"

def make_writers(output_dir: Path, *, overwrite: bool) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    writers: dict[str, Any] = {}
    for split_name, _ in SPLITS:
        path = output_dir / f"{split_name}.jsonl"
        if path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing split file: {path}")
        writers[split_name] = path.open("w", encoding="utf-8")
    return writers

def close_writers(writers: dict[str, Any]) -> None:
    for handle in writers.values():
        handle.close()

def write_record(writers: dict[str, Any], record: dict[str, Any], *, seed: int) -> str:
    split_name = split_for_id(str(record["id"]), seed)
    writers[split_name].write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    return split_name

def transformer_for(source_crs: str, target_crs: str) -> Transformer | None:
    if source_crs.upper() == target_crs.upper():
        return None
    return Transformer.from_crs(source_crs, target_crs, always_xy=True)

def transform_geometry(geom: BaseGeometry, transformer: Transformer | None) -> BaseGeometry:
    if transformer is None:
        return geom
    return shapely_transform(transformer.transform, geom)

def largest_polygon(geom: BaseGeometry) -> Polygon | None:
    if geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom
    if isinstance(geom, MultiPolygon):
        polygons = [part for part in geom.geoms if not part.is_empty and part.area > 0]
        if not polygons:
            return None
        return max(polygons, key=lambda part: part.area)
    return None

def round_coord_pair(x: float, y: float, digits: int) -> list[float]:
    return [round(float(x), digits), round(float(y), digits)]

def polygon_to_record(
    polygon: Polygon,
    *,
    object_id: str,
    tags: dict[str, Any],
    coord_digits: int,
    min_vertices: int,
) -> dict[str, Any] | None:
    if polygon.is_empty or polygon.area <= 0:
        return None
    coords = [round_coord_pair(x, y, coord_digits) for x, y in polygon.exterior.coords]
    if len(coords) < max(min_vertices, 4):
        return None
    centroid = polygon.centroid
    min_x, min_y, max_x, max_y = polygon.bounds
    return {
        "id": object_id,
        "type": "polygon",
        "coords": coords,
        "bbox": [round(float(min_x), coord_digits), round(float(min_y), coord_digits), round(float(max_x), coord_digits), round(float(max_y), coord_digits)],
        "centroid": round_coord_pair(centroid.x, centroid.y, coord_digits),
        "tags": tags,
    }

def fetch_microsoft_state_urls() -> dict[str, str]:
    text = open_url_text(MS_README_URL)
    urls = re.findall(r"https?://\S+?\.geojson\.zip", text)
    mapping: dict[str, str] = {}
    for url in urls:
        name = Path(url).name.replace(".geojson.zip", "")
        mapping[normalize_key(name)] = url
    if not mapping:
        raise RuntimeError(f"No Microsoft Building Footprints ZIP URLs found in {MS_README_URL}")
    return mapping

def resolve_microsoft_states(states: list[str], url_map: dict[str, str]) -> list[tuple[str, str]]:
    if len(states) == 1 and normalize_key(states[0]) == "all":
        return sorted(url_map.items())
    resolved = []
    for state in states:
        key = normalize_key(state)
        if key not in url_map:
            available = ", ".join(sorted(url_map)[:10])
            raise ValueError(f"Unknown Microsoft state '{state}'. Example keys: {available}, ...")
        resolved.append((key, url_map[key]))
    return resolved

def iter_geojson_features_from_zip(zip_path: Path) -> Iterator[dict[str, Any]]:
    try:
        import ijson
    except ImportError as exc:
        raise ImportError("Microsoft GeoJSON conversion requires ijson. Install requirements.txt first.") from exc

    with zipfile.ZipFile(zip_path) as zf:
        geojson_members = [name for name in zf.namelist() if name.lower().endswith(".geojson")]
        if not geojson_members:
            raise RuntimeError(f"No .geojson member found in {zip_path}")
        with zf.open(geojson_members[0]) as geojson_file:
            yield from ijson.items(geojson_file, "features.item")

def prepare_microsoft_buildings(args: argparse.Namespace) -> None:
    url_map = fetch_microsoft_state_urls()
    states = resolve_microsoft_states(args.states, url_map)
    transformer = transformer_for(args.source_crs, args.target_crs)
    writers = make_writers(args.output_dir, overwrite=args.overwrite)
    counts = {"train": 0, "val": 0, "test": 0, "skipped": 0}
    total = 0
    source_urls: list[str] = []

    try:
        for state_key, url in states:
            if args.max_records is not None and total >= args.max_records:
                break
            zip_path = args.raw_dir / "microsoft_buildings" / Path(url).name
            print(f"[Microsoft] {state_key}: {url}")
            download_url(url, zip_path, overwrite=args.overwrite_downloads)
            source_urls.append(url)
            state_index = 0
            state_total = 0
            for feature in iter_geojson_features_from_zip(zip_path):
                if args.max_records is not None and total >= args.max_records:
                    break
                if args.per_source_record_cap is not None and state_total >= args.per_source_record_cap:
                    break
                geom_payload = feature.get("geometry")
                if not geom_payload:
                    counts["skipped"] += 1
                    continue
                polygon = largest_polygon(transform_geometry(shape(geom_payload), transformer))
                if polygon is None:
                    counts["skipped"] += 1
                    continue
                props = feature.get("properties") or {}
                object_id = str(feature.get("id") or f"ms_building_{state_key}_{state_index}")
                record = polygon_to_record(
                    polygon,
                    object_id=object_id,
                    tags={"source": "Microsoft US Building Footprints", "state": state_key, **props},
                    coord_digits=args.coord_digits,
                    min_vertices=args.min_vertices,
                )
                state_index += 1
                if record is None:
                    counts["skipped"] += 1
                    continue
                split_name = write_record(writers, record, seed=args.seed)
                counts[split_name] += 1
                total += 1
                state_total += 1
            if args.delete_raw_after_convert:
                zip_path.unlink(missing_ok=True)
    finally:
        close_writers(writers)

    write_manifest(
        args.output_dir,
        dataset="microsoft_us_buildings",
        source_urls=source_urls,
        source_crs=args.source_crs,
        target_crs=args.target_crs,
        seed=args.seed,
        counts=counts,
        max_records=args.max_records,
        per_source_record_cap=args.per_source_record_cap,
    )
    print_summary("Microsoft US Building Footprints", counts)

def write_manifest(
    output_dir: Path,
    *,
    dataset: str,
    source_urls: list[str],
    source_crs: str,
    target_crs: str,
    seed: int,
    counts: dict[str, int],
    max_records: int | None,
    per_source_record_cap: int | None,
) -> None:
    manifest = {
        "dataset": dataset,
        "source_urls": source_urls,
        "source_crs": source_crs,
        "target_crs": target_crs,
        "split_policy": "stable SHA1 hash over object id",
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "seed": seed,
        "counts": counts,
        "max_records": max_records,
        "per_source_record_cap": per_source_record_cap,
    }
    (output_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

def print_summary(label: str, counts: dict[str, int]) -> None:
    total = counts["train"] + counts["val"] + counts["test"]
    print(f"{label}: wrote {total:,} objects (train={counts['train']:,}, val={counts['val']:,}, test={counts['test']:,}, skipped={counts['skipped']:,})")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", nargs="+", default=["Alabama"])
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--raw-dir", type=Path, default=ROOT / "data_raw")
    p.add_argument("--max-records", type=int, default=200000)
    p.add_argument("--per-source-record-cap", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--source-crs", default="EPSG:4326")
    p.add_argument("--target-crs", default="EPSG:5070")
    p.add_argument("--coord-digits", type=int, default=3)
    p.add_argument("--min-vertices", type=int, default=2)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--overwrite-downloads", action="store_true")
    p.add_argument("--delete-raw-after-convert", action="store_true")
    a=p.parse_args()
    if a.max_records <= 0: a.max_records = None
    prepare_microsoft_buildings(a)

if __name__ == "__main__":
    main()
