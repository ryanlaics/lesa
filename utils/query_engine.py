#!/usr/bin/env python3
"""
Compact GeoIndexer query engine.

This module focuses on high-performance strict-HNSW query execution.
"""

import os
import json
import numpy as np
import torch
from typing import List, Dict
import logging
import pickle
from .spatial_rtree import SimpleRTreeIndex

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
FUSED_ALPHA = 50.0
FUSED_HNSW_M = 32
FUSED_HNSW_EF_CONSTRUCTION = 200
FUSED_HNSW_EF_SEARCH = 256

try:
    from sklearn.cluster import KMeans
    _SK_AVAILABLE = True
except Exception:
    _SK_AVAILABLE = False

    class SimpleKMeans:
        def __init__(self, n_clusters, random_state=None, n_init='auto', max_iter=100):
            self.n_clusters = n_clusters
            self.random_state = random_state
            self.max_iter = max_iter
            self.cluster_centers_ = None
            
        def fit(self, X):
            if self.random_state is not None:
                np.random.seed(self.random_state)
            idx = np.random.choice(X.shape[0], self.n_clusters, replace=False)
            self.cluster_centers_ = X[idx].copy()
            for _ in range(self.max_iter):
                dists = np.sqrt(((X[:, np.newaxis] - self.cluster_centers_)**2).sum(axis=2))
                labels = np.argmin(dists, axis=1)
                new_centers = np.array([X[labels == i].mean(axis=0) if np.sum(labels == i) > 0 
                                      else self.cluster_centers_[i] 
                                      for i in range(self.n_clusters)])
                if np.allclose(self.cluster_centers_, new_centers):
                    break
                self.cluster_centers_ = new_centers
            return self
            
        def predict(self, X):
            dists = np.sqrt(((X[:, np.newaxis] - self.cluster_centers_)**2).sum(axis=2))
            return np.argmin(dists, axis=1)

    KMeans = SimpleKMeans

try:
    import hnswlib
    _HNSW_AVAILABLE = True
except ImportError:
    _HNSW_AVAILABLE = False

from .data_processing import GeometryProcessor
try:
    from model.location_autoencoder import LocationAutoencoder
except Exception:
    class LocationAutoencoder:
        def __init__(self, *args, **kwargs):
            raise ImportError("model.location_autoencoder is required; random fallback encoders are disabled.")

        def encode(self, x):
            raise ImportError("model.location_autoencoder is required; random fallback encoders are disabled.")

try:
    from model.shape_autoencoder import LightShapeAutoencoder64 as ShapeAutoencoder
except ImportError:
    class ShapeAutoencoder:
        def __init__(self, *args, **kwargs):
            raise ImportError("model.shape_autoencoder is required; random fallback encoders are disabled.")

        def encode(self, x):
            raise ImportError("model.shape_autoencoder is required; random fallback encoders are disabled.")

try:
    from model.shape_autoencoder_128 import LightShapeAutoencoder128
except Exception:
    class LightShapeAutoencoder128(ShapeAutoencoder):
        def __init__(self, latent_dim: int = 128):
            super().__init__(img_size=256, latent_dim=latent_dim)

from .hilbert_encoder import HilbertEncoder


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / (norms + 1e-9)

class NumpyIndex:
    def __init__(self, d, metric='l2'):
        self.d = d
        self.metric = metric
        self.data = None
        self.ids = None
    
    def add_items(self, data, ids):
        arr = np.asarray(data, dtype=np.float32)
        if self.metric == 'cosine':
            arr = _normalize_rows(arr)
        self.data = arr
        self.ids = ids
        
    def knn_query(self, query, k=10):
        if self.metric == 'cosine':
            sim = np.dot(self.data, query.T)
            indices = np.argsort(-sim, axis=0)[:k].T
            distances = 1 - sim[indices, 0]
            return indices, distances
        else:
            dists = np.linalg.norm(self.data - query, axis=1)
            indices = np.argsort(dists)[:k]
            return indices.reshape(1, -1), dists[indices].reshape(1, -1)

class GeoQueryEngine:
    def __init__(self, shape_model_path, location_model_path, shape_index_dir, location_index_dir, device='cpu', use_hilbert_location=False, hilbert_config=None, data_dir='data'):
        self.device = device
        self.data_dir = data_dir
        self.global_stats = self._load_global_stats()
        self.shape_index, self.shape_metadata = self._load_index(shape_index_dir, 'shape')
        self.location_index, self.location_metadata = self._load_index(location_index_dir, 'location')
        
        ids_shape = list(self.shape_metadata.get('ids', []))
        self.id_to_shape_idx = {str(ids_shape[i]): i for i in range(len(ids_shape))}
        ids_loc = list(self.location_metadata.get('ids', []))
        self.id_to_loc_idx = {str(ids_loc[i]): i for i in range(len(ids_loc))}
        
        self.original_data = {}
        # self._load_original_data() # Uncomment if needed for RTree

    def _load_global_stats(self):
        stats_file = os.path.join(self.data_dir, 'global_stats.json')
        try:
            with open(stats_file, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            possible_dirs = ['data/singapore_nonpoint', 'data/newyork_nonpoint']
            for d in possible_dirs:
                sf = os.path.join(d, 'global_stats.json')
                if os.path.exists(sf):
                     logger.info(f"Found global_stats.json in {d}")
                     with open(sf, 'r') as f:
                        return json.load(f)
            return {'mx': 0, 'my': 0, 'sx': 1, 'sy': 1}

    def _load_index(self, index_dir, name):
        meta_path = os.path.join(index_dir, f"{name}_index_metadata.pkl")
        if not os.path.exists(meta_path):
             meta_path = os.path.join(index_dir, f"{name}_index_metadata.json")
        
        # Fallback to test/train if generic not found
        prefix = ""
        if not os.path.exists(meta_path):
            for p in ['test_', 'train_']:
                mp = os.path.join(index_dir, f"{p}{name}_index_metadata.json")
                if os.path.exists(mp):
                    meta_path = mp
                    prefix = p
                    break

        if meta_path.endswith('.pkl'):
            with open(meta_path, 'rb') as f:
                metadata = pickle.load(f)
        else:
            with open(meta_path, 'r') as f:
                metadata = json.load(f)

        if 'embeddings' in metadata and metadata['embeddings']:
            embeddings = np.asarray(metadata['embeddings'], dtype=np.float32)
            embeddings = _normalize_rows(embeddings)
            metadata['embeddings'] = embeddings.tolist()
                
        index_path = os.path.join(index_dir, f"{prefix}{name}_index.bin")
        dim = len(metadata['embeddings'][0]) if 'embeddings' in metadata and len(metadata['embeddings']) > 0 else 128
        if name == 'location': dim = 8
        
        if _HNSW_AVAILABLE and os.path.exists(index_path):
            idx = hnswlib.Index(space='cosine', dim=dim)
            idx.load_index(index_path, max_elements=len(metadata['ids']))
            idx.set_ef(50)
            logger.info(f"Loaded {name} index: {len(metadata['ids'])} objects")
            return idx, metadata
        else:
            logger.warning(f"Using Numpy fallback for {name} index")
            idx = NumpyIndex(dim, metric='cosine')
            idx.add_items(np.array(metadata['embeddings']), metadata['ids'])
            return idx, metadata

    def _load_original_data(self):
        possible_dirs = [self.data_dir, 'data/singapore_nonpoint', 'data/newyork_nonpoint']
        for name in ['train', 'val', 'test']:
            loaded = False
            for d in possible_dirs:
                p = os.path.join(d, f'{name}.jsonl')
                if os.path.exists(p):
                    with open(p, 'r') as f:
                        for line in f:
                            obj = json.loads(line)
                            self.original_data[obj['id']] = obj
                    loaded = True
                    break
            if not loaded:
                logger.warning(f"Could not find {name}.jsonl")

class AdaptiveOptimizer:
    def __init__(self, shape_index, shape_metadata, location_index, location_metadata, encode_shape_fn=None):
        self.shape_index = shape_index
        self.shape_metadata = shape_metadata
        self.location_index = location_index
        self.location_metadata = location_metadata
        self.encode_shape_fn = encode_shape_fn
        self.grid_postings = None
        self.grid_size = 100
        self.shape_cluster_centers = None
        self.shape_cluster_counts = None
        self.tau_rho_default = 0.0
        self.tau_gamma_default = 0.0
        
        ids_shape = list(self.shape_metadata.get('ids', []))
        self.id_to_shape_idx = {str(ids_shape[i]): i for i in range(len(ids_shape))}
        ids_loc = list(self.location_metadata.get('ids', []))
        self.id_to_loc_idx = {str(ids_loc[i]): i for i in range(len(ids_loc))}

    def fit(self):
        coords = np.asarray(self.location_metadata.get('coordinates', []), dtype=np.float64)
        if len(coords) == 0: return
        self.min_x, self.min_y = np.min(coords, axis=0)
        self.max_x, self.max_y = np.max(coords, axis=0)
        self.step_x = (self.max_x - self.min_x) / self.grid_size
        self.step_y = (self.max_y - self.min_y) / self.grid_size
        if self.step_x == 0: self.step_x = 1
        if self.step_y == 0: self.step_y = 1
        
        self.grid_postings = {}
        densities = []
        for i, (x, y) in enumerate(coords):
            gx = int((x - self.min_x) / self.step_x)
            gy = int((y - self.min_y) / self.step_y)
            k = (gx, gy)
            if k not in self.grid_postings: self.grid_postings[k] = []
            self.grid_postings[k].append(i)
        for i, (x, y) in enumerate(coords):
            gx = int((x - self.min_x) / self.step_x)
            gy = int((y - self.min_y) / self.step_y)
            densities.append(len(self.grid_postings.get((gx, gy), [])))
        densities = np.asarray(densities, dtype=np.float32)
        nonzero = densities[densities > 0]
        self.tau_rho_default = float(np.percentile(nonzero, 80)) if len(nonzero) else 0.0

        embeddings = np.asarray(self.shape_metadata.get('embeddings', []), dtype=np.float32)
        if len(embeddings) == 0:
            return
        embeddings = _normalize_rows(embeddings)
        n_clusters = min(128, max(16, int(np.sqrt(max(len(embeddings), 1) / 20.0))))
        n_clusters = min(n_clusters, len(embeddings))
        if n_clusters <= 1:
            self.shape_cluster_centers = embeddings[:1]
            self.shape_cluster_counts = np.array([len(embeddings)], dtype=np.int32)
            self.tau_gamma_default = 0.0
            return

        sample_size = min(len(embeddings), 20000)
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(embeddings), size=sample_size, replace=False)
        sample = embeddings[sample_idx]
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto', max_iter=50)
        kmeans.fit(sample)
        centers = _normalize_rows(np.asarray(kmeans.cluster_centers_, dtype=np.float32))

        labels = []
        batch_size = 4096
        for start in range(0, len(embeddings), batch_size):
            batch = embeddings[start:start + batch_size]
            sims = np.dot(batch, centers.T)
            labels.append(np.argmax(sims, axis=1))
        labels = np.concatenate(labels, axis=0)
        counts = np.bincount(labels, minlength=n_clusters).astype(np.int32)
        self.shape_cluster_centers = centers
        self.shape_cluster_counts = counts
        max_count = float(max(int(counts.max()), 1))
        rarity = 1.0 - (counts[labels].astype(np.float32) / max_count)
        self.tau_gamma_default = float(np.percentile(rarity, 80))
            
    def get_density(self, coord):
        if self.grid_postings is None: return 0
        gx = int((coord[0] - self.min_x) / self.step_x)
        gy = int((coord[1] - self.min_y) / self.step_y)
        return len(self.grid_postings.get((gx, gy), []))

    def get_rarity(self, emb):
        if self.shape_cluster_centers is None or self.shape_cluster_counts is None:
            return 0.0
        q = np.asarray(emb, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-9)
        sims = np.dot(self.shape_cluster_centers, q)
        label = int(np.argmax(sims))
        count = float(self.shape_cluster_counts[label])
        max_count = float(max(int(self.shape_cluster_counts.max()), 1))
        return 1.0 - (count / max_count)

    def _rect_cells(self, rect):
        xmin, ymin, xmax, ymax = rect
        gxmin = int((xmin - self.min_x) / self.step_x)
        gymin = int((ymin - self.min_y) / self.step_y)
        gxmax = int((xmax - self.min_x) / self.step_x)
        gymax = int((ymax - self.min_y) / self.step_y)
        cells = []
        for x in range(gxmin, gxmax + 1):
            for y in range(gymin, gymax + 1):
                cells.append((x, y))
        return cells

    def _query_rect_candidates(self, rect):
        if self.grid_postings is None:
            return []
        cells = self._rect_cells(rect)
        out = []
        seen = set()
        for cid in cells:
            for idx in self.grid_postings.get(cid, []):
                if idx not in seen:
                    seen.add(idx)
                    out.append(idx)
        return out
        
    def execute_query(self, query_shape, query_loc_rect, k, alpha=0.5, tau_rho=None, tau_gamma=None, lam=5):
        if isinstance(query_shape, dict) and self.encode_shape_fn is not None:
            qemb = self.encode_shape_fn(query_shape)
        else:
            qemb = np.asarray(query_shape, dtype=np.float32)
        qnorm = np.linalg.norm(qemb) + 1e-9
        qemb = qemb / qnorm
        cx = 0.5 * (float(query_loc_rect[0]) + float(query_loc_rect[2]))
        cy = 0.5 * (float(query_loc_rect[1]) + float(query_loc_rect[3]))
        rho = self.get_density(np.array([cx, cy], dtype=np.float64))
        gamma = self.get_rarity(qemb)
        if tau_rho is None:
            tau_rho = self.tau_rho_default
        if tau_gamma is None:
            tau_gamma = self.tau_gamma_default
        results = []
        if rho > tau_rho and gamma > tau_gamma:
            kk = int(max(k * int(lam), k))
            indices, distances = self.shape_index.knn_query(qemb.reshape(1, -1), k=kk)
            xmin, ymin, xmax, ymax = [float(v) for v in query_loc_rect]
            rect = (xmin, ymin, xmax, ymax)
            for idx, dist in zip(indices[0], distances[0]):
                obj_id = self.shape_metadata['ids'][idx]
                loc_idx = self.id_to_loc_idx.get(str(obj_id), None)
                if loc_idx is None:
                    continue
                lon, lat = self.location_metadata['coordinates'][loc_idx]
                if lon >= rect[0] and lon <= rect[2] and lat >= rect[1] and lat <= rect[3]:
                    results.append({'id': obj_id, 'score': float(1.0 - dist)})
            results.sort(key=lambda x: x['score'], reverse=True)
            return results[:k]
        else:
            xmin, ymin, xmax, ymax = [float(v) for v in query_loc_rect]
            rect = (xmin, ymin, xmax, ymax)
            cand_loc_idx = self._query_rect_candidates(rect)
            coords = np.asarray(self.location_metadata.get('coordinates', np.zeros((0, 2))), dtype=np.float64)
            ids = self.location_metadata.get('ids', [])
            cand = []
            for i in cand_loc_idx:
                lon, lat = coords[i]
                if not (xmin <= lon <= xmax and ymin <= lat <= ymax):
                    continue
                obj_id = ids[i]
                sidx = self.id_to_shape_idx.get(str(obj_id), None)
                if sidx is None:
                    continue
                semb = self.shape_metadata['embeddings'][sidx]
                n = np.linalg.norm(semb) + 1e-9
                semb = semb / n
                sim = float(np.dot(semb, qemb))
                cand.append({'id': obj_id, 'score': sim})
            cand.sort(key=lambda x: x['score'], reverse=True)
            return cand[:k]

class StaticLocationFirst:
    def __init__(self, shape_metadata, location_metadata, encode_shape_fn=None):
        self.shape_metadata = shape_metadata
        self.location_metadata = location_metadata
        self.encode_shape_fn = encode_shape_fn
        
        # Build R-Tree for efficient spatial filtering
        logger.info("Building R-Tree for StaticLocationFirst...")
        self.rtree = SimpleRTreeIndex(max_children=64)
        ids = location_metadata['ids']
        coords = np.asarray(location_metadata['coordinates'], dtype=np.float64)
        
        # Create MBRs (points)
        bboxes = []
        for i in range(coords.shape[0]):
            x, y = coords[i]
            bboxes.append([x, y, x, y])
            
        self.rtree.build(ids, np.stack(bboxes))
        
        ids_shape = list(self.shape_metadata.get('ids', []))
        self.id_to_shape_idx = {str(ids_shape[i]): i for i in range(len(ids_shape))}

    def execute(self, query_shape, query_loc_rect, k: int) -> List[Dict]:
        if isinstance(query_shape, dict) and self.encode_shape_fn is not None:
            qemb = self.encode_shape_fn(query_shape)
        else:
            qemb = np.asarray(query_shape, dtype=np.float32)
        n = np.linalg.norm(qemb) + 1e-9
        qemb = qemb / n
        
        # 1. R-Tree Filter
        cand_indices = self.rtree.query_rect(query_loc_rect)
        
        # 2. Refine by Shape
        candidates = []
        ids = self.location_metadata['ids']
        
        for idx in cand_indices:
            obj_id = ids[idx]
            sidx = self.id_to_shape_idx.get(str(obj_id))
            if sidx is None:
                continue
                
            semb = np.asarray(self.shape_metadata['embeddings'][sidx], dtype=np.float32)
            m = np.linalg.norm(semb) + 1e-9
            semb = semb / m
            sim = float(np.dot(semb, qemb))
            candidates.append({'id': obj_id, 'score': sim})
            
        candidates.sort(key=lambda x: x['score'], reverse=True)
        return candidates[:k]

class StaticShapeFirst:
    def __init__(self, shape_index, shape_metadata, location_metadata, encode_shape_fn=None):
        self.shape_index = shape_index
        self.shape_metadata = shape_metadata
        self.location_metadata = location_metadata
        self.encode_shape_fn = encode_shape_fn
        ids_loc = list(self.location_metadata.get('ids', []))
        self.id_to_loc_idx = {str(ids_loc[i]): i for i in range(len(ids_loc))}

    def execute(self, query_shape, query_loc_rect, k: int, lam: int = 10, fail_if_insufficient: bool = False) -> List[Dict]:
        if isinstance(query_shape, dict) and self.encode_shape_fn is not None:
            qemb = self.encode_shape_fn(query_shape)
        else:
            qemb = np.asarray(query_shape, dtype=np.float32)
        n = np.linalg.norm(qemb) + 1e-9
        qemb = qemb / n
        kk = int(max(k * int(lam), k))
        indices, distances = self.shape_index.knn_query(qemb.reshape(1, -1), k=kk)
        xmin, ymin, xmax, ymax = [float(v) for v in query_loc_rect]
        rect = (xmin, ymin, xmax, ymax)
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            obj_id = self.shape_metadata['ids'][idx]
            loc_idx = self.id_to_loc_idx.get(str(obj_id), None)
            if loc_idx is None:
                continue
            lon, lat = self.location_metadata['coordinates'][loc_idx]
            if lon >= rect[0] and lon <= rect[2] and lat >= rect[1] and lat <= rect[3]:
                results.append({'id': obj_id, 'score': float(1.0 - dist)})
        results.sort(key=lambda x: x['score'], reverse=True)
        if fail_if_insufficient and len(results) < k:
            return []
        return results[:k]

def _to_points(obj) -> np.ndarray:
    arr = np.asarray(obj, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        arr = arr.reshape(-1, 2)
    return arr

def _pairwise(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aa = a.astype(np.float64)
    bb = b.astype(np.float64)
    d = aa[:, None, :] - bb[None, :, :]
    return np.sqrt(np.sum(d * d, axis=2))

def _hausdorff(a: np.ndarray, b: np.ndarray) -> float:
    D = _pairwise(a, b)
    h1 = float(np.max(np.min(D, axis=1))) if a.size > 0 else 0.0
    h2 = float(np.max(np.min(D, axis=0))) if b.size > 0 else 0.0
    return max(h1, h2)

def _chamfer(a: np.ndarray, b: np.ndarray) -> float:
    D = _pairwise(a, b)
    c1 = float(np.mean(np.min(D, axis=1))) if a.size > 0 else 0.0
    c2 = float(np.mean(np.min(D, axis=0))) if b.size > 0 else 0.0
    return c1 + c2

from .spatial_rtree import SimpleRTreeIndex

class MBRFilterBaseline:
    """
    Baseline: R-Tree Filter -> Shape Refinement.
    """
    def __init__(self, shape_metadata, location_metadata, encode_shape_fn=None):
        self.shape_metadata = shape_metadata
        self.location_metadata = location_metadata
        self.encode_shape_fn = encode_shape_fn
        
        # Build R-Tree in memory
        logger.info("Building in-memory R-Tree for MBRFilterBaseline...")
        self.rtree = SimpleRTreeIndex(max_children=64)
        ids = location_metadata['ids']
        coords = np.asarray(location_metadata['coordinates'], dtype=np.float64)
        
        # Create small MBRs for points
        bboxes = []
        for i in range(coords.shape[0]):
            x, y = coords[i]
            bboxes.append([x, y, x, y])
        
        self.rtree.build(ids, np.stack(bboxes))
        
        shape_ids = list(self.shape_metadata.get('ids', []))
        self.id_to_shape_idx = {str(shape_ids[i]): i for i in range(len(shape_ids))}
        
    def execute(self, query_shape, query_loc_rect, k: int) -> List[Dict]:
        if isinstance(query_shape, dict) and self.encode_shape_fn is not None:
            qemb = self.encode_shape_fn(query_shape)
        else:
            qemb = np.asarray(query_shape, dtype=np.float32)
        n = np.linalg.norm(qemb) + 1e-9
        qemb = qemb / n
        
        # 1. R-Tree Filter
        cand_indices = self.rtree.query_rect(query_loc_rect)
        
        # 2. Refine by Shape
        candidates = []
        ids = self.location_metadata['ids']
        
        for idx in cand_indices:
            obj_id = ids[idx]
            sidx = self.id_to_shape_idx.get(str(obj_id))
            if sidx is None:
                continue
                
            semb = np.asarray(self.shape_metadata['embeddings'][sidx], dtype=np.float32)
            m = np.linalg.norm(semb) + 1e-9
            semb = semb / m
            sim = float(np.dot(semb, qemb))
            candidates.append({'id': obj_id, 'score': sim})
            
        candidates.sort(key=lambda x: x['score'], reverse=True)
        return candidates[:k]

class FusedHNSWBaseline:
    def __init__(self, shape_metadata, location_metadata, encode_shape_fn=None):
        self.shape_metadata = shape_metadata
        self.location_metadata = location_metadata
        self.encode_shape_fn = encode_shape_fn
        ids_shape = list(self.shape_metadata.get('ids', []))
        self.id_to_shape_idx = {str(ids_shape[i]): i for i in range(len(ids_shape))}
        self.ids = []
        self.vectors = []
        locs = np.asarray(self.location_metadata.get('coordinates', np.zeros((0, 2))), dtype=np.float32)
        loc_ids = self.location_metadata.get('ids', [])
        if len(locs) > 0:
            self.min_loc = np.min(locs, axis=0)
            self.max_loc = np.max(locs, axis=0)
            self.scale_loc = self.max_loc - self.min_loc
            self.scale_loc[self.scale_loc == 0] = 1.0
        else:
            self.min_loc = np.zeros(2, dtype=np.float32)
            self.scale_loc = np.ones(2, dtype=np.float32)
        for i, obj_id in enumerate(loc_ids):
            sidx = self.id_to_shape_idx.get(str(obj_id), None)
            if sidx is None: continue
            semb = np.asarray(self.shape_metadata['embeddings'][sidx], dtype=np.float32)
            norm = np.linalg.norm(semb) + 1e-9
            semb = semb / norm
            lvec = ((locs[i] - self.min_loc) / self.scale_loc) * FUSED_ALPHA
            fused = np.concatenate([semb, lvec]).astype(np.float32)
            self.vectors.append(fused)
            self.ids.append(obj_id)
        self.vectors = np.array(self.vectors, dtype=np.float32)
        self.use_hnsw = False
        if _HNSW_AVAILABLE and len(self.vectors) > 0:
            try:
                dim = self.vectors.shape[1]
                self.index = hnswlib.Index(space='l2', dim=dim)
                self.index.init_index(
                    max_elements=len(self.vectors),
                    ef_construction=FUSED_HNSW_EF_CONSTRUCTION,
                    M=FUSED_HNSW_M,
                )
                self.index.add_items(self.vectors, np.arange(len(self.vectors)))
                self.index.set_ef(FUSED_HNSW_EF_SEARCH)
                self.use_hnsw = True
            except Exception as e:
                logger.warning(f"Failed to use HNSW for Fused Baseline: {e}")
        
    def execute(self, query_shape, query_loc_rect, k: int) -> List[Dict]:
        if isinstance(query_shape, dict) and self.encode_shape_fn is not None:
            qemb = self.encode_shape_fn(query_shape)
        else:
            qemb = np.asarray(query_shape, dtype=np.float32)
        qemb = qemb / (np.linalg.norm(qemb) + 1e-9)
        cx = 0.5 * (float(query_loc_rect[0]) + float(query_loc_rect[2]))
        cy = 0.5 * (float(query_loc_rect[1]) + float(query_loc_rect[3]))
        lvec = ((np.array([cx, cy], dtype=np.float32) - self.min_loc) / self.scale_loc) * FUSED_ALPHA
        qvec = np.concatenate([qemb, lvec]).astype(np.float32)
        if self.use_hnsw:
            labels, distances = self.index.knn_query(qvec, k=k)
            res = []
            for lbl, dist in zip(labels[0], distances[0]):
                res.append({'id': self.ids[lbl], 'score': float(-dist)})
            return res
        else:
            if len(self.vectors) == 0: return []
            dists = np.sum((self.vectors - qvec) ** 2, axis=1)
            idxs = np.argsort(dists)[:k]
            res = []
            for idx in idxs:
                res.append({'id': self.ids[idx], 'score': float(-dists[idx])})
            return res
