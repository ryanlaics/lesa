import os
import json
import numpy as np
import logging

try:
    import hnswlib
    _HNSW_AVAILABLE = True
except ImportError:
    _HNSW_AVAILABLE = False

logger = logging.getLogger(__name__)


def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    vecs = np.asarray(arr, dtype=np.float32)
    if vecs.size == 0:
        return vecs
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / (norms + 1e-9)

class HNSWIndexBuilder:
    def __init__(self, embed_dim, space='cosine'):
        self.embed_dim = embed_dim
        self.space = space
        
    def build_shape_index(self, embeddings, ids, save_path):
        return self._build_index(embeddings, ids, save_path, {}, 'shape')

    def build_location_index(self, embeddings, ids, coordinates, save_path):
        extra_data = {'coordinates': coordinates.tolist()}
        return self._build_index(embeddings, ids, save_path, extra_data, 'location')

    def _build_index(self, embeddings, ids, save_path, extra_data, tag):
        vecs = np.asarray(embeddings, dtype=np.float32)
        if self.space == 'cosine':
            vecs = _normalize_rows(vecs)
        count = len(vecs)
        metadata = {
            'ids': ids,
            'embeddings': vecs.tolist(),
            'embed_dim': self.embed_dim,
            **extra_data
        }
        
        # Save metadata
        metadata_path = save_path.replace('.bin', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f)
        
        if _HNSW_AVAILABLE:
            try:
                p = hnswlib.Index(space=self.space, dim=self.embed_dim)
                p.init_index(max_elements=count, ef_construction=200, M=16)
                p.add_items(vecs, np.arange(count))
                p.save_index(save_path)
                logger.info(f"Saved {tag} index to {save_path}")
            except Exception as e:
                logger.error(f"Failed to build HNSW index: {e}")
        else:
            logger.warning(f"hnswlib not available, skipping {tag} index file creation. Only metadata saved.")
            
        return {'count': count, 'metadata_path': metadata_path}
