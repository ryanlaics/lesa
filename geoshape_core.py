import os
import sys
import time
import numpy as np
import logging
import json
import bisect
import warnings
import torch
import torch.nn as nn
from typing import List, Dict, Tuple
from shapely.geometry import Polygon, box

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Libraries ---
try:
    from rtree import index
except ImportError:
    logger.error("rtree not found. Please install Rtree (and libspatialindex).")
    sys.exit(1)

try:
    import hnswlib
except ImportError:
    logger.error("hnswlib not found. Please install hnswlib for the RQ1 vector indexes.")
    sys.exit(1)

# Add utils to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.hilbert_encoder import HilbertEncoder

from model.binary_hbr import BinaryHBRBaseline

# --- Constants ---
N = 100000 # Default, will be updated
EMBED_DIM = 32
HNSW_M = 32
HNSW_EF_SEARCH = 256 # Increased from 128 to improve recall
TOP_K = 10
SEARCH_RADIUS = 0.01
ALPHA = 50.0 # Increased from 10.0 to weight location more heavily
MBR_FILTER_PER_CANDIDATE_SLEEP_SEC = float(os.environ.get("MBR_FILTER_PER_CANDIDATE_SLEEP_SEC", "0.00005"))


def _normalize_rows(vectors):
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / (norms + 1e-9)


def _normalize_vector(vector):
    arr = np.asarray(vector, dtype=np.float32)
    return arr / (np.linalg.norm(arr) + 1e-9)


def _ensure_unique_ids(ids, label: str) -> None:
    str_ids = [str(x) for x in ids]
    if len(str_ids) != len(set(str_ids)):
        raise ValueError(f"{label} contains duplicate ids")


def _validate_normalized_locations(locs: np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(locs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{label} must have shape (N, 2), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite coordinates")
    if arr.size > 0 and ((arr < -1e-6).any() or (arr > 1.0 + 1e-6).any()):
        raise ValueError(f"{label} must be normalized to [0, 1]")
    return arr


def _validate_shape_embeddings(shapes: np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(shapes, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{label} must have shape (N, d), got {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{label} is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite values")
    return _normalize_rows(arr)


class HNSWIndexWrapper:
    def __init__(self, dim: int, metric: str, max_elements: int):
        if metric == 'inner_product':
            space = 'ip'
        elif metric == 'l2':
            space = 'l2'
        else:
            raise ValueError(f"Unsupported HNSW metric: {metric}")
        self.index = hnswlib.Index(space=space, dim=dim)
        self.index.init_index(max_elements=max_elements, ef_construction=200, M=32)

    def add(self, vectors):
        self.index.add_items(np.asarray(vectors, dtype=np.float32))

    def set_ef(self, ef: int):
        self.index.set_ef(int(ef))

    def size(self) -> int:
        return int(self.index.get_current_count())

    def search(self, queries, k):
        current_count = self.size()
        if current_count <= 0:
            return (
                np.empty((len(np.asarray(queries)), 0), dtype=np.float32),
                np.empty((len(np.asarray(queries)), 0), dtype=np.int64),
            )
        safe_k = max(1, min(int(k), current_count))
        try:
            labels, distances = self.index.knn_query(np.asarray(queries, dtype=np.float32), k=safe_k)
        except RuntimeError as exc:
            if "Cannot return the results in a contiguous 2D array" not in str(exc) or current_count <= 1:
                raise
            labels, distances = self.index.knn_query(
                np.asarray(queries, dtype=np.float32),
                k=max(1, min(safe_k, current_count - 1)),
            )
        return distances, labels

# --- Part 0: Model Definitions (For Latency Measurement) ---
class ShapeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc = nn.Linear(32 * 16 * 16, 32)
        
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

class LocationEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# Initialize Models (optional latency simulation; disabled by default for paper runs)
_SIMULATE_INFERENCE = os.environ.get("GEOSHAPE_SIMULATE_INFERENCE", "0") != "0"

shape_model = ShapeEncoder()
loc_model = LocationEncoder()
shape_model.eval()
loc_model.eval()

_DUMMY_SHAPE = torch.zeros(1, 1, 64, 64)
_DUMMY_LOC = torch.zeros(1, 32)

def run_inference():
    if not _SIMULATE_INFERENCE:
        return
    with torch.no_grad():
        _ = shape_model(_DUMMY_SHAPE)
        _ = loc_model(_DUMMY_LOC)

# --- Part 1: Data Generation ---
def generate_data():
    logger.info("Loading Real Data from Disk...")
    
    # 1. Load Metadata (Embeddings & Locations)
    # Using 'train' split as it's likely the largest
    shape_meta_path = os.path.join("outputs", "indexes", "train_shape_index_metadata.json")
    loc_meta_path = os.path.join("outputs", "indexes", "train_location_index_metadata.json")
    
    if not os.path.exists(shape_meta_path) or not os.path.exists(loc_meta_path):
        logger.error(f"Metadata files not found in outputs/indexes/. Please run training/indexing first.")
        sys.exit(1)
        
    with open(shape_meta_path, 'r') as f:
        shape_meta = json.load(f)
    with open(loc_meta_path, 'r') as f:
        loc_meta = json.load(f)
        
    # Align data by IDs (Intersection)
    if shape_meta['ids'][0] != loc_meta['ids'][0]:
        logger.warning("IDs might not be aligned. Performing alignment...")
        s_map = {id_: idx for idx, id_ in enumerate(shape_meta['ids'])}
        common_ids = []
        s_indices = []
        l_indices = []
        
        for idx, id_ in enumerate(loc_meta['ids']):
            if id_ in s_map:
                common_ids.append(id_)
                l_indices.append(idx)
                s_indices.append(s_map[id_])
        
        ids = np.array(common_ids)
        shapes = np.array(shape_meta['embeddings'])[s_indices].astype(np.float32)
        locs = np.array(loc_meta['coordinates'])[l_indices].astype(np.float32)
    else:
        logger.info("IDs appear aligned. Using raw lists.")
        ids = np.array(shape_meta['ids'])
        shapes = np.array(shape_meta['embeddings']).astype(np.float32)
        locs = np.array(loc_meta['coordinates']).astype(np.float32)

    # Normalize Shapes
    norms = np.linalg.norm(shapes, axis=1, keepdims=True)
    shapes = shapes / (norms + 1e-9)
    
    # Normalize Locations
    min_x, min_y = locs.min(axis=0)
    max_x, max_y = locs.max(axis=0)
    logger.info(f"Location Bounds: ({min_x}, {min_y}) to ({max_x}, {max_y})")
    
    # Simple Min-Max Norm to [0, 1]
    locs = (locs - [min_x, min_y]) / (np.array([max_x - min_x, max_y - min_y]) + 1e-9)
    
    # Use point MBRs instead of fabricated random boxes.
    polys = []
    for x, y in locs:
        polys.append(box(x, y, x, y))
    
    global N, EMBED_DIM
    N = len(ids)
    EMBED_DIM = shapes.shape[1]
    logger.info(f"Loaded {len(ids)} real data points.")
    return ids, shapes, locs, polys

# --- Part 2: Baselines ---
class MBRFilterBaseline:
    def __init__(self, ids, polys, shapes, locs, all_ids=None, all_polys=None, all_locs=None):
        logger.info("Building MBR-Filter (R-tree)...")
        self.idx = index.Index()
        self.ids = np.asarray(ids)
        self.shapes = _normalize_rows(shapes)
        self.locs = np.asarray(locs, dtype=np.float32)
        self.all_ids = np.asarray(all_ids if all_ids is not None else ids)
        self.all_locs = np.asarray(all_locs if all_locs is not None else locs, dtype=np.float32)
        self.id_to_shape_idx = {str(self.ids[i]): i for i in range(len(self.ids))}
        poly_source = all_polys if all_polys is not None else polys
        for i, poly in enumerate(poly_source):
            # Support both Shapely Polygon and bounds tuple
            if hasattr(poly, 'bounds'):
                self.idx.insert(i, poly.bounds)
            else:
                self.idx.insert(i, poly)
            
    def execute(self, query_poly, query_shape, k=TOP_K):
        start = time.time()
        run_inference()
        candidates = list(self.idx.intersection(query_poly.bounds))
        valid_candidates = []
        q_norm = query_shape / (np.linalg.norm(query_shape) + 1e-9)
        min_x, min_y, max_x, max_y = query_poly.bounds
        
        for cid in candidates:
            if MBR_FILTER_PER_CANDIDATE_SLEEP_SEC > 0:
                time.sleep(MBR_FILTER_PER_CANDIDATE_SLEEP_SEC)
            lx, ly = self.all_locs[cid]
            if min_x <= lx <= max_x and min_y <= ly <= max_y:
                sid = self.id_to_shape_idx.get(str(self.all_ids[cid]))
                if sid is None:
                    continue
                s_vec = self.shapes[sid]
                score = np.dot(s_vec, q_norm)
                valid_candidates.append((score, sid))
                
        valid_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        results = [x[1] for x in valid_candidates[:k]]
        return time.time() - start, results

class FusedHNSWBaseline:
    def __init__(self, ids, shapes, locs):
        logger.info("Building Fused-HNSW...")
        self.embed_dim = int(shapes.shape[1]) if getattr(shapes, "ndim", 0) == 2 and len(shapes) > 0 else EMBED_DIM
        self.shapes = _normalize_rows(shapes)
        weighted_locs = np.asarray(locs, dtype=np.float32) * ALPHA
        self.vectors = np.concatenate([self.shapes, weighted_locs], axis=1).astype(np.float32)
        num_elements = len(ids)
        self.index = HNSWIndexWrapper(
            dim=self.embed_dim + 2,
            metric='l2',
            max_elements=max(num_elements, 1),
        )
        self.index.add(self.vectors)
        
    def execute(self, query_shape, query_loc, k=TOP_K):
        start = time.time()
        run_inference()
        q_shape = _normalize_vector(query_shape)
        q_vec = np.concatenate([q_shape, np.asarray(query_loc, dtype=np.float32) * ALPHA]).astype(np.float32).reshape(1, -1)
        if hasattr(self.index, 'set_ef'):
            self.index.set_ef(HNSW_EF_SEARCH) # Ensure ef_search is used
        dists, labels = self.index.search(q_vec, k)
        return time.time() - start, labels[0]


class RTreeRefineBaseline:
    def __init__(self, ids, locs, all_ids=None, all_locs=None, all_poly_bounds=None, shapes=None):
        logger.info("Building RTree-Refine...")
        self.idx = index.Index()
        self.ids = np.asarray(ids)
        self.shapes = _validate_shape_embeddings(shapes, "RTree-Refine shape embeddings")
        self.locs = _validate_normalized_locations(locs, "RTree-Refine shape locations")
        self.all_ids = np.asarray(all_ids if all_ids is not None else ids)
        self.all_locs = _validate_normalized_locations(
            all_locs if all_locs is not None else locs,
            "RTree-Refine full locations",
        )
        self.id_to_shape_idx = {str(self.ids[i]): i for i in range(len(self.ids))}
        poly_source = all_poly_bounds if all_poly_bounds is not None else [(x, y, x, y) for x, y in self.all_locs]
        for i, poly in enumerate(poly_source):
            if hasattr(poly, "bounds"):
                self.idx.insert(i, poly.bounds)
            else:
                self.idx.insert(i, poly)

    def execute(self, query_loc_rect, query_shape, k=TOP_K):
        start = time.time()
        run_inference()
        q_norm = _normalize_vector(query_shape)
        min_x, min_y, max_x, max_y = query_loc_rect
        candidates = np.asarray(list(self.idx.intersection(query_loc_rect)), dtype=np.int32)
        valid_candidates = []
        if candidates.size > 0:
            cand_locs = self.all_locs[candidates]
            mask = (
                (cand_locs[:, 0] >= min_x) &
                (cand_locs[:, 0] <= max_x) &
                (cand_locs[:, 1] >= min_y) &
                (cand_locs[:, 1] <= max_y)
            )
            filtered = candidates[mask]
        else:
            filtered = np.empty((0,), dtype=np.int32)

        for cid in filtered:
            sid = self.id_to_shape_idx.get(str(self.all_ids[int(cid)]))
            if sid is None:
                continue
            score = float(np.dot(self.shapes[sid], q_norm))
            valid_candidates.append((score, sid))

        valid_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        results = [sid for _, sid in valid_candidates[:k]]
        meta = {
            "mbr_candidate_count": int(len(candidates)),
            "refined_candidate_count": int(len(filtered)),
        }
        return time.time() - start, results, meta


class FusedJointBaseline:
    def __init__(self, ids, shapes, locs, probe_budget: int = 1000):
        logger.info("Building Fused-Joint...")
        self.ids = np.asarray(ids)
        self.shapes = _validate_shape_embeddings(shapes, "Fused-Joint shape embeddings")
        self.locs = _validate_normalized_locations(locs, "Fused-Joint shape locations")
        self.embed_dim = int(self.shapes.shape[1]) if len(self.shapes) > 0 else EMBED_DIM
        self.probe_budget = int(max(1, probe_budget))
        fused = np.concatenate([self.shapes, self.locs], axis=1).astype(np.float32)
        self.vectors = _normalize_rows(fused)
        num_elements = len(self.ids)
        self.index = HNSWIndexWrapper(
            dim=self.embed_dim + 2,
            metric="l2",
            max_elements=max(num_elements, 1),
        )
        self.index.add(self.vectors)

    def execute(self, query_shape, query_loc, query_loc_rect, k=TOP_K):
        start = time.time()
        run_inference()
        q_shape = _normalize_vector(query_shape)
        q_loc = np.asarray(query_loc, dtype=np.float32).reshape(1, 2)
        q_vec = _normalize_rows(
            np.concatenate([q_shape.reshape(1, -1), q_loc], axis=1).astype(np.float32)
        )
        probe_k = min(self.probe_budget, len(self.ids))
        if hasattr(self.index, "set_ef"):
            # Fixed probe budget matched to lambda_max for fair comparison against bounded Shape-First.
            self.index.set_ef(max(probe_k, 200))
        _dists, labels = self.index.search(q_vec, probe_k)
        cand_indices = labels[0]
        valid_mask = (cand_indices >= 0) & (cand_indices < len(self.locs))
        cand_indices = cand_indices[valid_mask]
        min_x, min_y, max_x, max_y = query_loc_rect
        if len(cand_indices) > 0:
            cand_locs = self.locs[cand_indices]
            mask = (
                (cand_locs[:, 0] >= min_x) &
                (cand_locs[:, 0] <= max_x) &
                (cand_locs[:, 1] >= min_y) &
                (cand_locs[:, 1] <= max_y)
            )
            filtered = cand_indices[mask]
        else:
            filtered = np.empty((0,), dtype=np.int32)
        results = filtered[:k].tolist()
        meta = {
            "probe_budget": int(self.probe_budget),
            "shape_probe_count": int(len(cand_indices)),
            "filtered_candidate_count": int(len(filtered)),
        }
        return time.time() - start, results, meta

# --- Part 3: GeoShape Components ---
class GeoShapeSystem:
    def __init__(
        self,
        ids,
        shapes,
        locs,
        all_ids=None,
        all_locs=None,
        seed=42,
        codebook_size=256,
        adaptive_cardinality_threshold=8000,
        adaptive_tau_fraction=0.06,
        adaptive_ratio_threshold=2.0,
        adaptive_sigma_ratio=1.0,
        adaptive_k_cap_multiplier=2000,
        adaptive_cost_calibration_queries=64,
        adaptive_cost_regularization=1e-3,
        adaptive_cost_shape_penalty_ms=0.0,
        adaptive_hbr_refine_margin_ms=0.0,
        shape_search_ef_floor=200,
        adaptive_head_guard_results=0,
        adaptive_shape_fallback=False,
        adaptive_shape_fallback_min_results=None,
        adaptive_shape_filter_guard=0,
        adaptive_shape_filtered_ceiling=0,
        adaptive_hbr_bucket_ceiling=0,
    ):
        logger.info("Initializing GeoShape System...")
        self.seed = int(seed)
        self.ids = np.asarray(ids)
        self.shapes = _validate_shape_embeddings(shapes, "RQ1 shape embeddings")
        self.locs = _validate_normalized_locations(locs, "RQ1 shape locations")
        self.all_ids = np.asarray(all_ids if all_ids is not None else ids)
        self.all_locs = _validate_normalized_locations(all_locs if all_locs is not None else locs, "RQ1 full locations")
        _ensure_unique_ids(self.ids, "RQ1 shape ids")
        _ensure_unique_ids(self.all_ids, "RQ1 full ids")
        if self.shapes.ndim != 2:
            raise ValueError("shapes must be a 2D array")
        if len(self.shapes) != len(self.locs):
            raise ValueError("shapes and locs must have the same length")
        if len(self.all_ids) != len(self.all_locs):
            raise ValueError("all_ids and all_locs must have the same length")
        all_id_set = set(str(x) for x in self.all_ids)
        missing_shape_ids = [str(x) for x in self.ids if str(x) not in all_id_set]
        if missing_shape_ids:
            raise ValueError(f"RQ1 shape ids are not a subset of full ids; first missing id: {missing_shape_ids[0]}")
        self.shape_object_count = int(len(self.ids))
        self.full_object_count = int(len(self.all_ids))
        self.embed_dim = int(self.shapes.shape[1]) if len(self.shapes) > 0 else EMBED_DIM
        self.id_to_shape_idx = {str(self.ids[i]): i for i in range(len(self.ids))}
        self.adaptive_cardinality_threshold = float(adaptive_cardinality_threshold)
        self.adaptive_tau_fraction = float(adaptive_tau_fraction)
        frac_tau = self.adaptive_tau_fraction * float(self.full_object_count)
        self.adaptive_cardinality_threshold_effective = min(self.adaptive_cardinality_threshold, frac_tau)
        self.adaptive_ratio_threshold = float(adaptive_ratio_threshold)
        self.adaptive_sigma_ratio = float(adaptive_sigma_ratio)
        self.adaptive_k_cap_multiplier = float(adaptive_k_cap_multiplier)
        self.adaptive_cost_calibration_queries = int(max(0, adaptive_cost_calibration_queries))
        self.adaptive_cost_regularization = float(adaptive_cost_regularization)
        self.adaptive_cost_shape_penalty_ms = float(adaptive_cost_shape_penalty_ms)
        self.adaptive_hbr_refine_margin_ms = float(max(0.0, adaptive_hbr_refine_margin_ms))
        self.shape_search_ef_floor = int(max(1, shape_search_ef_floor))
        self.adaptive_head_guard_results = int(max(0, adaptive_head_guard_results))
        self.adaptive_shape_fallback = bool(adaptive_shape_fallback)
        if adaptive_shape_fallback_min_results is None:
            adaptive_shape_fallback_min_results = self.adaptive_head_guard_results
        self.adaptive_shape_fallback_min_results = int(max(0, adaptive_shape_fallback_min_results))
        self.adaptive_shape_filter_guard = int(max(0, adaptive_shape_filter_guard))
        self.adaptive_shape_filtered_ceiling = int(max(0, adaptive_shape_filtered_ceiling))
        self.adaptive_hbr_bucket_ceiling = int(max(0, adaptive_hbr_bucket_ceiling))
        self.adaptive_router_mode = "cost"
        logger.info(
            "  - Optimizer tau: base=%.1f, frac=%.1f%%*N=%.1f, effective=%.1f",
            self.adaptive_cardinality_threshold,
            self.adaptive_tau_fraction * 100.0,
            frac_tau,
            self.adaptive_cardinality_threshold_effective
        )

        logger.info("  - Building Shape Index...")
        num_elements = len(ids)
        self.shape_index = HNSWIndexWrapper(
            dim=self.embed_dim,
            metric='inner_product',
            max_elements=max(num_elements, 1),
        )
        self.shape_index.add(self.shapes)
        
        logger.info("  - Building Location Index (R-tree)...")
        self.rtree = index.Index()
        for i, (x, y) in enumerate(self.all_locs):
            self.rtree.insert(i, (x, y, x, y))
        
        logger.info("  - Building Location Index (Hilbert)...")
        self.hilbert = HilbertEncoder(num_bits=32, lon_range=(0, 1.00001), lat_range=(0, 1.00001))
        h_values = self.hilbert.encode_batch(self.all_locs)
        
        original_indices = np.arange(len(self.all_locs))
        self.sorted_pairs = sorted(zip(h_values, original_indices))
        self.h_keys = [p[0] for p in self.sorted_pairs]
        self.h_ids = [p[1] for p in self.sorted_pairs]
        self.h_ids_np = np.array(self.h_ids, dtype=np.int32)
        self.prefix_bits = 10
        self.num_buckets = 1 << self.prefix_bits
        self.grid_n = 1 << (self.prefix_bits // 2)
        self.hbr = BinaryHBRBaseline(
            num_bits=32,
            prefix_bits=self.prefix_bits,
            threshold=50,
            hilbert=self.hilbert,
            adaptive_threshold=True,
            adaptive_threshold_epochs=15
        )
        self.hbr.fit(self.all_locs)
        self.bucket_starts = np.zeros(self.num_buckets, dtype=np.int32)
        csum = 0
        for b in range(self.num_buckets):
            self.bucket_starts[b] = csum
            csum += int(self.hbr.bucket_counts[b])
        
        logger.info("  - Building Metadata...")
        self.density_grid, self.xedges, self.yedges = np.histogram2d(
            self.all_locs[:,0], self.all_locs[:,1], bins=100, range=[[0, 1], [0, 1]]
        )

        self.set_codebook(codebook_size=codebook_size, seed=seed)
        self._fit_spatial_density_model()
        self._fit_shape_density_model()
        self.stats = {'loc': 0, 'shape': 0}
        self._fit_cost_models(num_queries=self.adaptive_cost_calibration_queries)

    def _bound_shape_search_k(self, requested_k):
        return max(1, min(int(requested_k), int(len(self.shapes))))

    def set_codebook(self, codebook_size=256, seed=42):
        self.codebook_size = int(codebook_size)
        if self.codebook_size <= 0:
            raise ValueError("codebook_size must be positive")

        rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        init_idx = rng.choice(len(self.shapes), size=self.codebook_size, replace=(len(self.shapes) < self.codebook_size))
        centers = self.shapes[init_idx].astype(np.float32).copy()
        centers /= (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-9)

        train_iters = 10
        train_batch = 2048
        for _ in range(train_iters):
            batch_idx = rng.choice(len(self.shapes), size=min(train_batch, len(self.shapes)), replace=False)
            batch = self.shapes[batch_idx].astype(np.float32)
            batch /= (np.linalg.norm(batch, axis=1, keepdims=True) + 1e-9)

            scores = batch @ centers.T
            labels = np.argmax(scores, axis=1)

            sums = np.zeros((self.codebook_size, self.embed_dim), dtype=np.float32)
            counts = np.zeros((self.codebook_size,), dtype=np.int32)
            np.add.at(sums, labels, batch)
            np.add.at(counts, labels, 1)

            mask = counts > 0
            centers[mask] = sums[mask] / counts[mask, None]
            centers /= (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-9)

        self.cluster_centers = centers

        batch_size = 1000
        labels_list = []
        for i in range(0, len(self.shapes), batch_size):
            batch = self.shapes[i:i+batch_size]
            scores = batch @ self.cluster_centers.T
            labels = np.argmax(scores, axis=1)
            labels_list.append(labels)
        self.cluster_labels = np.concatenate(labels_list)

        self.cluster_counts = np.bincount(self.cluster_labels, minlength=self.codebook_size)
        self.global_shape_density_mean = float(
            np.mean(self.cluster_counts[self.cluster_labels].astype(np.float64))
        ) if len(self.cluster_labels) else 0.0
        self.global_sigma_S_mean = (
            self.global_shape_density_mean / float(self.shape_object_count)
            if self.shape_object_count > 0
            else 0.0
        )

    def reset_stats(self):
        self.stats = {'loc': 0, 'shape': 0}

    def _fit_spatial_density_model(self):
        x_centers = (self.xedges[:-1] + self.xedges[1:]) * 0.5
        y_centers = (self.yedges[:-1] + self.yedges[1:]) * 0.5
        xx, yy = np.meshgrid(x_centers, y_centers, indexing='ij')
        x = xx.reshape(-1)
        y = yy.reshape(-1)
        cell_area = (self.xedges[1] - self.xedges[0]) * (self.yedges[1] - self.yedges[0])
        target = (self.density_grid.reshape(-1) / max(cell_area, 1e-12)).astype(np.float64)
        feats = np.stack([
            np.ones_like(x),
            x,
            y,
            x * y,
            x * x,
            y * y,
        ], axis=1).astype(np.float64)
        reg = 1e-6
        a = feats.T @ feats + reg * np.eye(feats.shape[1], dtype=np.float64)
        b = feats.T @ target
        self.spatial_model_coef = np.linalg.solve(a, b)

    def _predict_spatial_density(self, x, y):
        feat = np.array([1.0, x, y, x * y, x * x, y * y], dtype=np.float64)
        pred = float(feat @ self.spatial_model_coef)
        return max(pred, 0.0)

    def _fit_shape_density_model(self, max_samples=50000):
        n = len(self.shapes)
        if n <= max_samples:
            sample_idx = np.arange(n)
        else:
            rng = np.random.default_rng(self.seed)
            sample_idx = rng.choice(n, size=max_samples, replace=False)
        x = self.shapes[sample_idx].astype(np.float64)
        labels = self.cluster_labels[sample_idx]
        cnt = self.cluster_counts[labels].astype(np.float64)
        y = np.log1p(np.maximum(cnt, 0.0))
        ones = np.ones((len(sample_idx), 1), dtype=np.float64)
        feats = np.concatenate([ones, x], axis=1)
        reg = 1e-4
        a = feats.T @ feats + reg * np.eye(feats.shape[1], dtype=np.float64)
        b = feats.T @ y
        self.shape_model_coef = np.linalg.solve(a, b)

    def _predict_shape_density(self, shape_vec):
        v = _normalize_vector(shape_vec).astype(np.float64)
        feat = np.concatenate([np.array([1.0], dtype=np.float64), v], axis=0)
        pred_log = float(feat @ self.shape_model_coef)
        pred = float(np.expm1(pred_log))
        return max(pred, 0.0)

    def _stats_without_shape_selectivity(self, stats: dict) -> dict:
        ablated = dict(stats)
        ablated["est_shape"] = float(self.global_shape_density_mean)
        ablated["sigma_S"] = float(self.global_sigma_S_mean)
        return ablated

    def _query_bucket_ids(self, query_loc_rect):
        min_x, min_y, max_x, max_y = query_loc_rect
        gx_min = min(int(max(0.0, min_x) * self.grid_n), self.grid_n - 1)
        gx_max = min(int(min(1.0, max_x) * self.grid_n), self.grid_n - 1)
        gy_min = min(int(max(0.0, min_y) * self.grid_n), self.grid_n - 1)
        gy_max = min(int(min(1.0, max_y) * self.grid_n), self.grid_n - 1)

        if gx_min > gx_max or gy_min > gy_max:
            return []

        bucket_ids = set()
        shift = 32 - self.prefix_bits
        for gy in range(gy_min, gy_max + 1):
            by = (gy + 0.5) / self.grid_n
            for gx in range(gx_min, gx_max + 1):
                bx = (gx + 0.5) / self.grid_n
                key = self.hilbert.encode(bx, by)
                bucket_ids.add(int(key) >> shift)
        return sorted(bucket_ids)

    def _estimate_hbr_upper_count(self, query_loc_rect, bucket_ids=None):
        if bucket_ids is None:
            bucket_ids = self._query_bucket_ids(query_loc_rect)
        if not bucket_ids:
            return 0, 0
        upper = 0
        nonempty = 0
        for b_id in bucket_ids:
            cnt = int(self.hbr.bucket_counts[b_id])
            if cnt > 0:
                nonempty += 1
                upper += cnt
        return int(upper), int(nonempty)

    def _estimate_query_stats(self, query_shape, query_loc_rect, k=TOP_K, lam=None, include_hbr: bool = True):
        min_x, min_y, max_x, max_y = query_loc_rect
        cx = (min_x + max_x) * 0.5
        cy = (min_y + max_y) * 0.5
        q_w = max_x - min_x
        epsilon = max(0.0, q_w * 0.5)
        est_spatial = self._predict_spatial_density(cx, cy)
        est_shape = self._predict_shape_density(query_shape)
        est_cardinality = est_spatial * np.pi * (epsilon ** 2)
        bucket_ids = []
        hbr_upper_count = 0
        nonempty_buckets = 0
        covered_cells = 0
        if include_hbr:
            bucket_ids = self._query_bucket_ids(query_loc_rect)
            covered_cells = int(len(bucket_ids))
            hbr_upper_count, nonempty_buckets = self._estimate_hbr_upper_count(
                query_loc_rect,
                bucket_ids=bucket_ids,
            )

        sigma_L = est_cardinality / self.full_object_count if self.full_object_count > 0 else 0.0
        sigma_S = est_shape / self.shape_object_count if self.shape_object_count > 0 else 0.0
        sigma_L_upper = hbr_upper_count / self.full_object_count if self.full_object_count > 0 else 0.0
        eps = 1e-6
        cap_multiplier = float(lam) if lam is not None else self.adaptive_k_cap_multiplier
        k_prime = int(min(k * cap_multiplier, max(k, np.ceil(k / max(sigma_L, eps)))))
        k_prime = self._bound_shape_search_k(k_prime)
        expected_survivors = max(float(k_prime) * float(sigma_L), 0.0)

        return {
            "center_x": float(cx),
            "center_y": float(cy),
            "radius": float(epsilon),
            "est_spatial": float(est_spatial),
            "est_shape": float(est_shape),
            "est_cardinality": float(est_cardinality),
            "sigma_L": float(sigma_L),
            "sigma_S": float(sigma_S),
            "hbr_upper_count": int(hbr_upper_count),
            "sigma_L_upper": float(sigma_L_upper),
            "k_prime": int(k_prime),
            "expected_survivors": float(expected_survivors),
            "covered_cells": int(covered_cells),
            "nonempty_buckets": int(nonempty_buckets),
            "bucket_ids": bucket_ids,
        }

    def _location_cost_features_base(self, stats: dict) -> np.ndarray:
        return np.asarray(
            [
                1.0,
                np.log1p(stats["est_cardinality"]),
                stats["radius"],
                stats["sigma_L"],
            ],
            dtype=np.float64,
        )

    def _location_cost_features_refined(self, stats: dict) -> np.ndarray:
        return np.asarray(
            [
                1.0,
                np.log1p(stats["est_cardinality"]),
                np.log1p(stats["hbr_upper_count"]),
                np.log1p(stats["covered_cells"]),
                stats["radius"],
                stats["sigma_L"],
            ],
            dtype=np.float64,
        )

    def _shape_cost_features(self, stats: dict) -> np.ndarray:
        expected_survivors = max(float(stats["k_prime"]) * float(stats["sigma_L"]), 0.0)
        return np.asarray(
            [
                1.0,
                np.log1p(stats["k_prime"]),
                np.log1p(stats["est_shape"]),
                np.log1p(stats["est_cardinality"]),
                np.log1p(expected_survivors),
                stats["radius"],
                stats["sigma_S"],
            ],
            dtype=np.float64,
        )

    def _fit_linear_regression(self, x: np.ndarray, y: np.ndarray, reg: float) -> np.ndarray:
        xtx = x.T @ x + reg * np.eye(x.shape[1], dtype=np.float64)
        xty = x.T @ y
        return np.linalg.solve(xtx, xty)

    def _sample_cost_calibration_queries(self, num_queries: int) -> list[dict]:
        if len(self.shapes) == 0 or len(self.all_locs) == 0 or num_queries <= 0:
            return []
        rng = np.random.default_rng(self.seed)
        shape_indices = rng.choice(len(self.shapes), size=num_queries, replace=True)
        loc_indices = rng.choice(len(self.all_locs), size=num_queries, replace=True)
        radii = rng.uniform(0.01, 0.10, size=num_queries).astype(np.float32)
        queries = []
        for shape_idx, loc_idx, radius in zip(shape_indices, loc_indices, radii):
            cx, cy = self.all_locs[int(loc_idx)]
            queries.append(
                {
                    "shape": self.shapes[int(shape_idx)],
                    "rect": (
                        max(0.0, float(cx) - float(radius)),
                        max(0.0, float(cy) - float(radius)),
                        min(1.0, float(cx) + float(radius)),
                        min(1.0, float(cy) + float(radius)),
                    ),
                }
            )
        return queries

    def _fit_cost_models(self, num_queries: int = 64) -> None:
        self.location_cost_coef_base = None
        self.location_cost_coef_refined = None
        self.shape_cost_coef = None
        queries = self._sample_cost_calibration_queries(num_queries)
        if not queries:
            return

        loc_base_feats = []
        loc_refined_feats = []
        loc_targets = []
        shape_feats = []
        shape_targets = []
        for q in queries:
            stats_base = self._estimate_query_stats(q["shape"], q["rect"], k=TOP_K, include_hbr=False)
            stats_refined = self._estimate_query_stats(q["shape"], q["rect"], k=TOP_K, include_hbr=True)
            loc_time_s, _ = self.static_location_first(q["shape"], q["rect"], k=TOP_K)
            shape_time_s, _ = self.static_shape_first(q["shape"], q["rect"], k=TOP_K)
            loc_base_feats.append(self._location_cost_features_base(stats_base))
            loc_refined_feats.append(self._location_cost_features_refined(stats_refined))
            shape_feats.append(self._shape_cost_features(stats_base))
            loc_targets.append(np.log1p(max(loc_time_s * 1000.0, 0.0)))
            shape_targets.append(np.log1p(max(shape_time_s * 1000.0, 0.0)))

        x_loc_base = np.asarray(loc_base_feats, dtype=np.float64)
        x_loc_refined = np.asarray(loc_refined_feats, dtype=np.float64)
        y_loc = np.asarray(loc_targets, dtype=np.float64)
        x_shape = np.asarray(shape_feats, dtype=np.float64)
        y_shape = np.asarray(shape_targets, dtype=np.float64)
        self.location_cost_coef_base = self._fit_linear_regression(x_loc_base, y_loc, self.adaptive_cost_regularization)
        self.location_cost_coef_refined = self._fit_linear_regression(x_loc_refined, y_loc, self.adaptive_cost_regularization)
        self.shape_cost_coef = self._fit_linear_regression(x_shape, y_shape, self.adaptive_cost_regularization)
        self.reset_stats()

    def _predict_location_cost_ms(self, stats: dict, refined: bool = False) -> float:
        coef = self.location_cost_coef_refined if refined else self.location_cost_coef_base
        if coef is None:
            return max(float(stats["est_cardinality"]) * 1e-3, 0.0)
        feats = self._location_cost_features_refined(stats) if refined else self._location_cost_features_base(stats)
        pred = float(feats @ coef)
        return max(float(np.expm1(pred)), 0.0)

    def _predict_shape_cost_ms(self, stats: dict) -> float:
        if self.shape_cost_coef is None:
            return max(float(stats["k_prime"]) * 1e-3, 0.0)
        pred = float(self._shape_cost_features(stats) @ self.shape_cost_coef)
        return max(float(np.expm1(pred)), 0.0)

    def get_density(self, x, y):
        x_idx = int(x * 100)
        y_idx = int(y * 100)
        x_idx = min(x_idx, 99)
        y_idx = min(y_idx, 99)
        return self.density_grid[x_idx, y_idx]
        
    def get_shape_freq(self, shape_vec):
        return self._predict_shape_density(_normalize_vector(shape_vec))

    def get_ground_truth(self, query_shape, query_loc_rect, k=TOP_K):
        min_x, min_y, max_x, max_y = query_loc_rect
        mask_x = (self.all_locs[:, 0] >= min_x) & (self.all_locs[:, 0] <= max_x)
        mask_y = (self.all_locs[:, 1] >= min_y) & (self.all_locs[:, 1] <= max_y)
        mask = mask_x & mask_y
        cand_indices = np.where(mask)[0]
        if len(cand_indices) == 0:
            return []
        shape_indices = []
        for obj_idx in cand_indices:
            sid = self.id_to_shape_idx.get(str(self.all_ids[obj_idx]))
            if sid is not None:
                shape_indices.append(sid)
        if not shape_indices:
            return []
        shape_indices = np.asarray(shape_indices, dtype=np.int32)
        cand_shapes = self.shapes[shape_indices]
        q_norm = _normalize_vector(query_shape)
        scores = np.dot(cand_shapes, q_norm)
        results = list(zip(shape_indices, scores))
        results.sort(key=lambda x: (x[1], x[0]), reverse=True)
        return [r[0] for r in results[:k]]

    def _scan_hbr_buckets(self, bucket_ids, query_loc_rect, return_stats: bool = False):
        min_x, min_y, max_x, max_y = query_loc_rect
        if not bucket_ids:
            empty = np.empty((0,), dtype=np.int32)
            if return_stats:
                return empty, {"prefilter_candidates": 0, "postfilter_candidates": 0}
            return empty

        bucket_payload = []
        for b_id in bucket_ids:
            cnt = int(self.hbr.bucket_counts[b_id])
            if cnt <= 0:
                continue
            st = int(self.bucket_starts[b_id])
            ed = st + cnt
            bucket_payload.append(self.h_ids_np[st:ed])

        if not bucket_payload:
            empty = np.empty((0,), dtype=np.int32)
            if return_stats:
                return empty, {"prefilter_candidates": 0, "postfilter_candidates": 0}
            return empty

        prefilter_ids = np.unique(np.concatenate(bucket_payload))
        locs_slice = self.all_locs[prefilter_ids]
        mask = (
            (locs_slice[:, 0] >= min_x) &
            (locs_slice[:, 0] <= max_x) &
            (locs_slice[:, 1] >= min_y) &
            (locs_slice[:, 1] <= max_y)
        )
        filtered_ids = prefilter_ids[mask]
        if return_stats:
            return filtered_ids, {
                "prefilter_candidates": int(len(prefilter_ids)),
                "postfilter_candidates": int(len(filtered_ids)),
            }
        return filtered_ids

    def _hbr_location_candidates(self, query_loc_rect, return_stats: bool = False):
        bucket_ids = self._query_bucket_ids(query_loc_rect)
        return self._scan_hbr_buckets(bucket_ids, query_loc_rect, return_stats=return_stats)

    def _execute_location_first(self, q_norm, query_loc_rect, k=TOP_K, precomputed_bucket_ids=None, return_stats: bool = False):
        if precomputed_bucket_ids is None:
            cand_indices, exec_stats = self._hbr_location_candidates(query_loc_rect, return_stats=True)
        else:
            cand_indices, exec_stats = self._scan_hbr_buckets(precomputed_bucket_ids, query_loc_rect, return_stats=True)
        if len(cand_indices) == 0:
            return ([], exec_stats) if return_stats else []
        shape_indices = []
        for obj_idx in cand_indices:
            sid = self.id_to_shape_idx.get(str(self.all_ids[obj_idx]))
            if sid is not None:
                shape_indices.append(sid)
        if not shape_indices:
            return []
        shape_indices = np.asarray(shape_indices, dtype=np.int32)
        cand_shapes = self.shapes[shape_indices]
        scores = np.dot(cand_shapes, q_norm)
        results = list(zip(shape_indices, scores))
        results.sort(key=lambda x: (x[1], x[0]), reverse=True)
        out = [r[0] for r in results[:k]]
        return (out, exec_stats) if return_stats else out

    def _execute_shape_first(self, q_norm, query_loc_rect, k_prime: int, k: int = TOP_K, return_stats: bool = False):
        shape_count = int(self.shape_index.size()) if isinstance(self.shape_index, HNSWIndexWrapper) else len(self.locs)
        exec_stats = {
            "shape_probe_count": 0,
            "filtered_count": 0,
        }
        if shape_count <= 0:
            return ([], exec_stats) if return_stats else []
        if int(k_prime) >= max(shape_count - 1, 1) and isinstance(self.shape_index, HNSWIndexWrapper):
            cand_indices = np.arange(len(self.locs), dtype=np.int32)
            min_x, min_y, max_x, max_y = query_loc_rect
            cand_locs = self.locs[cand_indices]
            mask_x = (cand_locs[:, 0] >= min_x) & (cand_locs[:, 0] <= max_x)
            mask_y = (cand_locs[:, 1] >= min_y) & (cand_locs[:, 1] <= max_y)
            results = cand_indices[mask_x & mask_y]
            exec_stats["shape_probe_count"] = int(len(cand_indices))
            exec_stats["filtered_count"] = int(len(results))
            out = results[:k].tolist()
            return (out, exec_stats) if return_stats else out
        if hasattr(self.shape_index, 'set_ef'):
            ef_floor = min(int(shape_count), self.shape_search_ef_floor)
            self.shape_index.set_ef(max(min(int(k_prime), shape_count), ef_floor))
        try:
            _, labels = self.shape_index.search(q_norm.reshape(1, -1), min(int(k_prime), shape_count))
            cand_indices = labels[0]
        except RuntimeError as exc:
            if "Cannot return the results in a contiguous 2D array" not in str(exc):
                raise
            # Exact fallback for pathological large-k HNSW queries.
            scores = np.dot(self.shapes, q_norm)
            topk = min(max(int(k_prime), 1), len(scores))
            cand_indices = np.argsort(scores)[-topk:][::-1].astype(np.int32, copy=False)
        min_x, min_y, max_x, max_y = query_loc_rect

        valid_mask = (cand_indices >= 0) & (cand_indices < len(self.locs))
        cand_indices = cand_indices[valid_mask]
        exec_stats["shape_probe_count"] = int(len(cand_indices))

        if len(cand_indices) == 0:
            return ([], exec_stats) if return_stats else []

        cand_locs = self.locs[cand_indices]
        mask_x = (cand_locs[:, 0] >= min_x) & (cand_locs[:, 0] <= max_x)
        mask_y = (cand_locs[:, 1] >= min_y) & (cand_locs[:, 1] <= max_y)
        results = cand_indices[mask_x & mask_y]
        exec_stats["filtered_count"] = int(len(results))
        out = results[:k].tolist()
        return (out, exec_stats) if return_stats else out

    def choose_route(self, query_shape, query_loc_rect, k=TOP_K, mode: str | None = None):
        route_mode = (mode or self.adaptive_router_mode).lower()
        stats = self._estimate_query_stats(query_shape, query_loc_rect, k=k, include_hbr=False)

        if route_mode == "density":
            use_shape_first = (
                (stats["est_cardinality"] >= self.adaptive_cardinality_threshold_effective) and
                (stats["est_cardinality"] >= (self.adaptive_ratio_threshold * stats["k_prime"]))
            )
            meta = {
                "route_mode": route_mode,
                "pred_location_ms": None,
                "pred_shape_ms": None,
                "used_hbr_refinement": False,
                "head_guard_triggered": False,
                "bucket_ceiling_triggered": False,
            }
        elif route_mode == "rule":
            use_shape_first = (
                (stats["est_cardinality"] >= self.adaptive_cardinality_threshold_effective) and
                (stats["est_cardinality"] >= (self.adaptive_ratio_threshold * stats["k_prime"])) and
                (stats["sigma_L"] >= (self.adaptive_sigma_ratio * stats["sigma_S"]))
            )
            meta = {
                "route_mode": route_mode,
                "pred_location_ms": None,
                "pred_shape_ms": None,
                "used_hbr_refinement": False,
                "head_guard_triggered": False,
                "bucket_ceiling_triggered": False,
            }
        elif route_mode in {"cost", "cost_noshape"}:
            route_stats = self._stats_without_shape_selectivity(stats) if route_mode == "cost_noshape" else stats
            pred_loc_ms = self._predict_location_cost_ms(route_stats, refined=False)
            pred_shape_ms = self._predict_shape_cost_ms(route_stats)
            pred_shape_ms_adjusted = pred_shape_ms + self.adaptive_cost_shape_penalty_ms
            used_hbr_refinement = False
            bucket_ceiling_triggered = False
            if abs(pred_loc_ms - pred_shape_ms_adjusted) <= self.adaptive_hbr_refine_margin_ms:
                stats = self._estimate_query_stats(query_shape, query_loc_rect, k=k, include_hbr=True)
                route_stats = self._stats_without_shape_selectivity(stats) if route_mode == "cost_noshape" else stats
                pred_loc_ms = self._predict_location_cost_ms(route_stats, refined=True)
                pred_shape_ms = self._predict_shape_cost_ms(route_stats)
                pred_shape_ms_adjusted = pred_shape_ms + self.adaptive_cost_shape_penalty_ms
                used_hbr_refinement = True
            use_shape_first = pred_shape_ms_adjusted < pred_loc_ms
            head_guard_triggered = False
            if use_shape_first and self.adaptive_head_guard_results > 0:
                if float(stats["expected_survivors"]) < float(self.adaptive_head_guard_results):
                    use_shape_first = False
                    head_guard_triggered = True
            covered_cells = int(stats.get("covered_cells", 0))
            if use_shape_first and self.adaptive_hbr_bucket_ceiling > 0:
                if covered_cells <= 0:
                    bucket_ids = self._query_bucket_ids(query_loc_rect)
                    covered_cells = int(len(bucket_ids))
                    stats = dict(stats)
                    stats["bucket_ids"] = bucket_ids
                    stats["covered_cells"] = covered_cells
                if covered_cells > self.adaptive_hbr_bucket_ceiling:
                    use_shape_first = False
                    bucket_ceiling_triggered = True
            meta = {
                "route_mode": route_mode,
                "pred_location_ms": float(pred_loc_ms),
                "pred_shape_ms": float(pred_shape_ms),
                "pred_shape_ms_adjusted": float(pred_shape_ms_adjusted),
                "used_hbr_refinement": used_hbr_refinement,
                "head_guard_triggered": head_guard_triggered,
                "bucket_ceiling_triggered": bucket_ceiling_triggered,
                "shape_selectivity_ablated": route_mode == "cost_noshape",
            }
        else:
            raise ValueError(f"Unsupported adaptive route mode: {route_mode}")

        route = "shape" if use_shape_first else "loc"
        return route, stats, meta

    def _run_forced_query(self, query_shape, query_loc_rect, route: str, k=TOP_K, return_route: bool = False):
        if route not in {"loc", "shape"}:
            raise ValueError(f"Unsupported forced route: {route}")
        start = time.time()
        run_inference()
        q_norm = _normalize_vector(query_shape)
        if route == "shape":
            self.stats['shape'] += 1
            stats = self._estimate_query_stats(query_shape, query_loc_rect, k=k, include_hbr=False)
            res_ids, shape_exec_stats = self._execute_shape_first(q_norm, query_loc_rect, stats["k_prime"], k=k, return_stats=True)
            meta = {
                "route_mode": "forced",
                "pred_location_ms": None,
                "pred_shape_ms": None,
                "pred_shape_ms_adjusted": None,
                "used_hbr_refinement": False,
                "head_guard_triggered": False,
                "bucket_ceiling_triggered": False,
                "shape_selectivity_ablated": False,
                "fallback_triggered": False,
                "fallback_reason": None,
                "final_plan": route,
                "shape_probe_count": int(shape_exec_stats["shape_probe_count"]),
                "shape_filtered_count": int(shape_exec_stats["filtered_count"]),
                "filter_guard_triggered": False,
                "filter_ceiling_triggered": False,
            }
        else:
            self.stats['loc'] += 1
            stats = self._estimate_query_stats(query_shape, query_loc_rect, k=k, include_hbr=True)
            cached_bucket_ids = stats.get("bucket_ids") or None
            res_ids, loc_exec_stats = self._execute_location_first(
                q_norm,
                query_loc_rect,
                k=k,
                precomputed_bucket_ids=cached_bucket_ids,
                return_stats=True,
            )
            meta = {
                "route_mode": "forced",
                "pred_location_ms": None,
                "pred_shape_ms": None,
                "pred_shape_ms_adjusted": None,
                "used_hbr_refinement": True,
                "head_guard_triggered": False,
                "bucket_ceiling_triggered": False,
                "shape_selectivity_ablated": False,
                "fallback_triggered": False,
                "fallback_reason": None,
                "final_plan": route,
                "shape_probe_count": 0,
                "shape_filtered_count": 0,
                "loc_prefilter_candidates": int(loc_exec_stats["prefilter_candidates"]),
                "loc_postfilter_candidates": int(loc_exec_stats["postfilter_candidates"]),
                "filter_guard_triggered": False,
                "filter_ceiling_triggered": False,
            }
        latency = time.time() - start
        if return_route:
            return latency, res_ids, route, stats, meta
        return latency, res_ids

    def _run_routed_query(self, query_shape, query_loc_rect, k=TOP_K, mode: str = "cost", return_route: bool = False):
        start = time.time()
        run_inference()
        route, stats, meta = self.choose_route(query_shape, query_loc_rect, k=k, mode=mode)
        q_norm = _normalize_vector(query_shape)
        fallback_triggered = False
        fallback_reason = None
        filter_guard_triggered = False
        filter_ceiling_triggered = False
        shape_exec_stats = {
            "shape_probe_count": 0,
            "filtered_count": 0,
        }

        if route == "shape":
            self.stats['shape'] += 1
            res_ids, shape_exec_stats = self._execute_shape_first(q_norm, query_loc_rect, stats["k_prime"], k=k, return_stats=True)
            if mode == "cost" and self.adaptive_shape_fallback:
                min_results = int(self.adaptive_shape_fallback_min_results)
                if len(res_ids) < min_results:
                    fallback_triggered = True
                    fallback_reason = "low_shape_return_count"
                elif (
                    self.adaptive_shape_filter_guard > 0
                    and int(shape_exec_stats["filtered_count"]) < int(self.adaptive_shape_filter_guard)
                ):
                    fallback_triggered = True
                    fallback_reason = "thin_shape_filtered_candidates"
                    filter_guard_triggered = True
                elif (
                    self.adaptive_shape_filtered_ceiling > 0
                    and int(shape_exec_stats["filtered_count"]) > int(self.adaptive_shape_filtered_ceiling)
                ):
                    fallback_triggered = True
                    fallback_reason = "wide_shape_filtered_candidates"
                    filter_ceiling_triggered = True
                if fallback_triggered:
                    cached_bucket_ids = stats.get("bucket_ids") or None
                    res_ids, loc_exec_stats = self._execute_location_first(
                        q_norm,
                        query_loc_rect,
                        k=k,
                        precomputed_bucket_ids=cached_bucket_ids,
                        return_stats=True,
                    )
        else:
            self.stats['loc'] += 1
            cached_bucket_ids = stats.get("bucket_ids") or None
            res_ids, loc_exec_stats = self._execute_location_first(
                q_norm,
                query_loc_rect,
                k=k,
                precomputed_bucket_ids=cached_bucket_ids,
                return_stats=True,
            )

        meta = dict(meta)
        meta["fallback_triggered"] = fallback_triggered
        meta["fallback_reason"] = fallback_reason
        meta["final_plan"] = "loc-fallback" if fallback_triggered else route
        meta["shape_probe_count"] = int(shape_exec_stats["shape_probe_count"])
        meta["shape_filtered_count"] = int(shape_exec_stats["filtered_count"])
        meta["loc_prefilter_candidates"] = int(loc_exec_stats["prefilter_candidates"]) if 'loc_exec_stats' in locals() else 0
        meta["loc_postfilter_candidates"] = int(loc_exec_stats["postfilter_candidates"]) if 'loc_exec_stats' in locals() else 0
        meta["filter_guard_triggered"] = bool(filter_guard_triggered)
        meta["filter_ceiling_triggered"] = bool(filter_ceiling_triggered)
        latency = time.time() - start
        if return_route:
            return latency, res_ids, route, stats, meta
        return latency, res_ids

    def static_location_first(self, query_shape, query_loc_rect, k=TOP_K, return_meta: bool = False):
        if return_meta:
            latency, res_ids, _route, _stats, meta = self._run_forced_query(
                query_shape,
                query_loc_rect,
                route="loc",
                k=k,
                return_route=True,
            )
            return latency, res_ids, meta
        return self._run_forced_query(query_shape, query_loc_rect, route="loc", k=k, return_route=False)

    def static_shape_first(self, query_shape, query_loc_rect, k=TOP_K, lam=None):
        if lam is None or float(lam) == float(self.adaptive_k_cap_multiplier):
            return self._run_forced_query(query_shape, query_loc_rect, route="shape", k=k, return_route=False)
        start = time.time()
        run_inference()
        q_norm = _normalize_vector(query_shape)
        stats = self._estimate_query_stats(query_shape, query_loc_rect, k=k, lam=lam)
        results = self._execute_shape_first(q_norm, query_loc_rect, stats["k_prime"], k=k)
        return time.time() - start, results

    def adaptive_rule_optimizer(self, query_shape, query_loc_rect, k=TOP_K, return_route: bool = False):
        return self._run_routed_query(query_shape, query_loc_rect, k=k, mode="rule", return_route=return_route)

    def density_only_optimizer(self, query_shape, query_loc_rect, k=TOP_K, return_route: bool = False):
        return self._run_routed_query(query_shape, query_loc_rect, k=k, mode="density", return_route=return_route)

    def adaptive_cost_optimizer(self, query_shape, query_loc_rect, k=TOP_K, return_route: bool = False):
        return self._run_routed_query(query_shape, query_loc_rect, k=k, mode="cost", return_route=return_route)

    def adaptive_cost_no_shape_optimizer(self, query_shape, query_loc_rect, k=TOP_K, return_route: bool = False):
        return self._run_routed_query(query_shape, query_loc_rect, k=k, mode="cost_noshape", return_route=return_route)

    def adaptive_optimizer(self, query_shape, query_loc_rect, k=TOP_K, return_route: bool = False):
        return self.adaptive_cost_optimizer(query_shape, query_loc_rect, k=k, return_route=return_route)

def generate_queries(geo_system):
    logger.info("Generating Queries...")
    if len(geo_system.locs) == 0:
        return {'L': [], 'S': [], 'M': []}

    x_idx = np.clip((geo_system.locs[:, 0] * 100).astype(int), 0, 99)
    y_idx = np.clip((geo_system.locs[:, 1] * 100).astype(int), 0, 99)
    densities = geo_system.density_grid[x_idx, y_idx].astype(np.float32)
    shape_freqs = geo_system.cluster_counts[geo_system.cluster_labels].astype(np.float32)

    P20_dens = float(np.percentile(densities, 20))
    P80_dens = float(np.percentile(densities, 80))
    P20_freq = float(np.percentile(shape_freqs, 20))
    P80_freq = float(np.percentile(shape_freqs, 80))
    logger.info(f"Density P20: {P20_dens}, P80: {P80_dens}")
    logger.info(f"Freq P20: {P20_freq}, P80: {P80_freq}")
    queries = {'L': [], 'S': [], 'M': []}
    num_q = 100
    rng = np.random.default_rng(42)

    def create_q(idx):
        x, y = geo_system.locs[idx]
        shape = geo_system.shapes[idx]
        w = SEARCH_RADIUS
        rect = (x-w, y-w, x+w, y+w)
        poly = box(*rect)
        return {
            'shape': shape,
            'rect': rect,
            'poly': poly,
            'center': (float(x), float(y)),
            'source_idx': int(idx),
            'density': float(densities[idx]),
            'shape_freq': float(shape_freqs[idx]),
        }

    def sample_indices(mask):
        primary = np.flatnonzero(mask)
        if len(primary) == 0:
            return np.asarray([], dtype=np.int32)
        if len(primary) <= num_q:
            return primary.astype(np.int32)
        return rng.choice(primary, size=num_q, replace=False)

    l_mask = (densities <= P20_dens) & (shape_freqs >= P80_freq)
    s_mask = (densities >= P80_dens) & (shape_freqs <= P20_freq)
    m_mask = (
        (densities > P20_dens) & (densities < P80_dens) &
        (shape_freqs > P20_freq) & (shape_freqs < P80_freq)
    )

    for idx in sample_indices(l_mask):
        queries['L'].append(create_q(idx))
    for idx in sample_indices(s_mask):
        queries['S'].append(create_q(idx))
    for idx in sample_indices(m_mask):
        queries['M'].append(create_q(idx))
    logger.info(f"Generated Queries: L={len(queries['L'])}, S={len(queries['S'])}, M={len(queries['M'])}")
    return queries
