"""Portable JSONL geometry input and CGE embedding extraction."""
import json
from pathlib import Path
import numpy as np
import torch
from model.shape_autoencoder import LightShapeAutoencoder64
from utils.data_processing import GeometryProcessor

def load_records(path):
    records = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r['type'] not in {'polygon', 'polyline'}:
            continue
        r.setdefault('id', str(len(records)))
        coords = np.asarray(r['coords'], dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 2:
            raise ValueError('Each geometry requires a two-column vertex array.')
        r.setdefault('bbox', [*coords.min(axis=0), *coords.max(axis=0)])
        if 'centroid' not in r:
            from shapely.geometry import Polygon, LineString
            geom = Polygon(coords) if r['type'] == 'polygon' else LineString(coords)
            c = geom.centroid
            r['centroid'] = [c.x, c.y]
        records.append(r)
    if not records:
        raise ValueError('No polygon or polyline records found.')
    return records

def load_encoder(weights, device='cpu'):
    model = LightShapeAutoencoder64(latent_dim=64).to(device)
    state = torch.load(weights, map_location=device, weights_only=True)
    if 'model_state_dict' in state:
        state = state['model_state_dict']
    model.load_state_dict(state)
    return model.eval()

def encode_records(model, records, batch_size=128):
    processor = GeometryProcessor(img_size=64)
    vectors = []
    device = next(model.parameters()).device
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            rasters = [processor.process_geometry(r, apply_pca=r['type']=='polygon')['image']
                       for r in records[start:start+batch_size]]
            x = torch.as_tensor(np.stack(rasters)[:,None], device=device)
            z = torch.nn.functional.normalize(model.encode(x), dim=1)
            vectors.append(z.cpu().numpy())
    return np.concatenate(vectors)

def normalize_locations(records):
    coords = np.asarray([r['centroid'] for r in records], dtype=np.float32)
    lower, upper = coords.min(axis=0), coords.max(axis=0)
    span = np.maximum(upper-lower, np.finfo(np.float32).eps)
    return (coords-lower)/span, lower, span
