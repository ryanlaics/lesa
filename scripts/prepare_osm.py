#!/usr/bin/env python3
"""Extract projected polygons and road polylines from public OSM PBF files."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import osmium
from pyproj import Transformer
from shapely import wkb


class OSMWriter(osmium.SimpleHandler):
    def __init__(self, output, target_crs, bbox, seed):
        super().__init__()
        self.factory = osmium.geom.WKBFactory()
        self.transformer = Transformer.from_crs('EPSG:4326', target_crs, always_xy=True)
        self.bbox, self.seed = bbox, seed
        self.handles = {s: (output / (s+'.jsonl')).open('w') for s in ('train','val','test')}
        self.counts = {s: 0 for s in self.handles}
        self.types = {'polygon': 0, 'polyline': 0}
        self.skipped = 0

    def emit(self, coords, kind, object_id):
        xy = np.asarray(coords, dtype=np.float64)[:, :2]
        if len(xy) < (4 if kind == 'polygon' else 2) or not np.isfinite(xy).all():
            self.skipped += 1
            return
        # Select complete geometries by their anchor; do not clip vertex sequences.
        lon, lat = xy.mean(axis=0)
        if self.bbox:
            a,b,c,d = self.bbox
            if not (a <= lon <= c and b <= lat <= d): return
        x,y = self.transformer.transform(xy[:,0], xy[:,1])
        xy = np.column_stack((x,y))
        if not np.isfinite(xy).all():
            self.skipped += 1
            return
        r = {'id': object_id, 'type': kind, 'coords': xy.tolist(),
             'bbox': [*xy.min(axis=0), *xy.max(axis=0)],
             'centroid': xy.mean(axis=0).tolist()}
        value = int.from_bytes(hashlib.sha1(f'{self.seed}:{object_id}'.encode()).digest()[:8], 'big') / 2**64
        split = 'train' if value < .70 else 'val' if value < .85 else 'test'
        self.handles[split].write(json.dumps(r, separators=(',',':'), allow_nan=False)+'\n')
        self.counts[split] += 1
        self.types[kind] += 1

    def way(self, way):
        tags = dict(way.tags)
        if 'highway' not in tags or tags.get('area') == 'yes': return
        try:
            coords = [(n.lon,n.lat) for n in way.nodes]
        except osmium.InvalidLocationError:
            self.skipped += 1
            return
        self.emit(coords, 'polyline', f'way_{way.id}')

    def area(self, area):
        tags = dict(area.tags)
        if not any(k in tags for k in ('building','landuse','natural','leisure','amenity','boundary')):
            return
        try:
            geom = wkb.loads(self.factory.create_multipolygon(area), hex=True)
        except (RuntimeError, ValueError):
            self.skipped += 1
            return
        prefix = 'way' if area.from_way() else 'relation'
        parts = list(geom.geoms) if geom.geom_type == 'MultiPolygon' else [geom]
        for i,p in enumerate(parts):
            if p.is_empty or not p.is_valid or p.area <= 0:
                self.skipped += 1
                continue
            self.emit(p.exterior.coords, 'polygon', f'{prefix}_{area.orig_id()}_part_{i}')

    def close(self):
        for h in self.handles.values(): h.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--dataset', choices=['OSM-NY','OSM-SG'], required=True)
    p.add_argument('--bbox', nargs=4, type=float, metavar=('MIN_LON','MIN_LAT','MAX_LON','MAX_LAT'))
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--target-crs')
    a = p.parse_args()
    if a.bbox and (a.bbox[0] >= a.bbox[2] or a.bbox[1] >= a.bbox[3]): p.error('Invalid bounding box.')
    crs = a.target_crs or ('EPSG:3414' if a.dataset == 'OSM-SG' else 'EPSG:3857')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ('train.jsonl','val.jsonl','test.jsonl','dataset_manifest.json'):
        if (a.output_dir/name).exists(): raise FileExistsError(a.output_dir/name)
    writer = OSMWriter(a.output_dir, crs, a.bbox, a.seed)
    try:
        writer.apply_file(str(a.input), locations=True, idx='flex_mem')
    finally:
        writer.close()
    if sum(writer.counts.values()) == 0: raise ValueError('No geometries selected.')
    manifest = {'dataset': a.dataset, 'source_file': a.input.name,
                'source_crs': 'EPSG:4326', 'target_crs': crs, 'bbox': a.bbox,
                'selection': 'OSM building/region areas and highway ways; complete geometries selected by mean-vertex anchor',
                'polygon_representation': 'exterior rings; multipart polygons emitted separately',
                'centroid_convention': 'mean of supplied projected vertices',
                'split_policy': 'SHA1(seed:object_id)', 'split_ratios': [.70,.15,.15],
                'seed': a.seed, 'counts': writer.counts, 'types': writer.types, 'skipped': writer.skipped}
    (a.output_dir/'dataset_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))

if __name__ == '__main__':
    main()
