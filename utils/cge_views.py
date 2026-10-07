"""CGE clean and perturbed raster views."""
import numpy as np
import torch

def is_polyline_geom(geom_type: str) -> bool:
    return str(geom_type).lower() in {'polyline', 'linestring', 'multilinestring', 'line'}

def resolve_shape_apply_pca(shape_apply_pca, geom_type: str) -> bool:
    if isinstance(shape_apply_pca, dict):
        gt = str(geom_type).lower()
        if gt in shape_apply_pca:
            return bool(shape_apply_pca[gt])
        return bool(shape_apply_pca.get('__default__', True))
    return bool(shape_apply_pca)

def resolve_corruption_cfg(corruption_cfg, geom_type: str):
    if corruption_cfg is None:
        return None
    cfg = dict(corruption_cfg)
    if is_polyline_geom(geom_type):
        scale = float(cfg.get('polyline_jitter_scale', 1.0))
        cfg['jitter_rel'] = float(cfg['jitter_rel']) * scale
        cfg['vsplit_jitter_rel'] = float(cfg['vsplit_jitter_rel']) * scale
        cfg['esplit_jitter_rel'] = float(cfg['esplit_jitter_rel']) * scale
        if bool(cfg.get('polyline_disable_edge_split', False)):
            cfg['max_edge_splits'] = 0
    cfg.pop('polyline_jitter_scale', None)
    cfg.pop('polyline_disable_edge_split', None)
    return cfg

def rotate_coords_random(coords: np.ndarray, max_deg: float) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32)
    if len(coords) == 0 or float(max_deg) <= 0:
        return coords
    angle = np.deg2rad(np.random.uniform(-float(max_deg), float(max_deg)))
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    center = np.mean(coords, axis=0, keepdims=True)
    centered = coords - center
    return (centered @ rot.T + center).astype(np.float32)

def render_batch_from_items(items, geometry_processor, img_size, apply_pca, corruption_cfg=None, rotation_deg: float = 0.0) -> torch.Tensor:
    arr = []
    for item in items:
        coords = np.asarray(item.get('coords', []), dtype=np.float32)
        geom_type = item.get('type', 'polyline')
        item_apply_pca = resolve_shape_apply_pca(apply_pca, geom_type)
        item_corruption_cfg = resolve_corruption_cfg(corruption_cfg, geom_type)
        if float(rotation_deg) > 0 and coords.shape[0] > 1:
            coords = rotate_coords_random(coords, float(rotation_deg))
        if item_corruption_cfg is not None and coords.shape[0] > 1:
            coords = geometry_processor.apply_composite_augmentations(
                coords,
                geom_type=geom_type,
                apply_prob=float(item_corruption_cfg['apply_prob']),
                jitter_rel=float(item_corruption_cfg['jitter_rel']),
                vsplit_jitter_rel=float(item_corruption_cfg['vsplit_jitter_rel']),
                esplit_jitter_rel=float(item_corruption_cfg['esplit_jitter_rel']),
                max_edge_splits=int(item_corruption_cfg['max_edge_splits']),
            )
        processed = geometry_processor.process_geometry(
            item,
            apply_pca=item_apply_pca,
            apply_rotation=False,
            coords_override=coords,
        )
        image = processed['image']
        if image.ndim == 2:
            image = image[None]
        arr.append(image.astype(np.float32))
    if not arr:
        return torch.zeros((0, 1, img_size, img_size), dtype=torch.float32)
    return torch.from_numpy(np.stack(arr, axis=0)).float()
