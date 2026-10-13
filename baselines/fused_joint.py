import numpy as np
import hnswlib, time, logging
TOP_K=10
EMBED_DIM=64
logger=logging.getLogger(__name__)
def run_inference(): pass
def _normalize_rows(vectors):
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / (norms + 1e-9)

def _normalize_vector(vector):
    arr = np.asarray(vector, dtype=np.float32)
    return arr / (np.linalg.norm(arr) + 1e-9)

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
