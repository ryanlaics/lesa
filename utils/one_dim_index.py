#!/usr/bin/env python3
"""
One-dimensional index structure.

This implementation is optimized for 1D location embeddings using a sorted
array and binary search.
"""

import numpy as np
import pickle
import json
import os
from typing import List, Tuple, Optional, Dict
import logging

logger = logging.getLogger(__name__)


class OneDimIndex:
    """
    Specialized index for one-dimensional data.

    Values are stored in sorted order for efficient range and nearest-neighbor
    queries.
    """
    
    def __init__(self):
        self.sorted_values = None
        self.sorted_indices = None
        self.ids = None
        self.coordinates = None
        self.metadata = {}
    
    def build(self, embeddings: np.ndarray, ids: List[str], 
              coordinates: Optional[np.ndarray] = None) -> Dict:
        """
        Build a one-dimensional index.
        
        Args:
            embeddings: One-dimensional embedding vectors with shape (N, 1) or (N,).
            ids: Object id list.
            coordinates: Optional original coordinates with shape (N, 2).
            
        Returns:
            Build metadata.
        """
        # Ensure a one-dimensional array.
        if embeddings.ndim == 2:
            embeddings = embeddings.flatten()
        
        if embeddings.ndim != 1:
            raise ValueError(f"Expected 1D embeddings, got shape {embeddings.shape}")
        
        # Build sorted index.
        self.sorted_indices = np.argsort(embeddings)
        self.sorted_values = embeddings[self.sorted_indices]
        self.ids = [ids[i] for i in self.sorted_indices]
        
        if coordinates is not None:
            self.coordinates = coordinates[self.sorted_indices]
        
        self.metadata = {
            'num_elements': len(embeddings),
            'min_value': float(self.sorted_values[0]),
            'max_value': float(self.sorted_values[-1]),
            'embed_dim': 1
        }
        
        logger.info(f"Built 1D index with {len(embeddings)} elements")
        logger.info(f"Value range: [{self.metadata['min_value']:.6f}, {self.metadata['max_value']:.6f}]")
        
        return self.metadata
    
    def query_knn(self, query_value: float, k: int = 10) -> List[Tuple[str, float, float]]:
        """
        K-nearest-neighbor query.
        
        Args:
            query_value: Query value.
            k: Number of results to return.
            
        Returns:
            [(id, distance, value), ...] sorted by distance.
        """
        if self.sorted_values is None:
            raise ValueError("Index not built yet")
        
        # Find insertion position with binary search.
        insert_pos = np.searchsorted(self.sorted_values, query_value)
        
        # Collect candidate points.
        candidates = []
        
        # Expand left.
        left = insert_pos - 1
        while left >= 0 and len(candidates) < k * 2:
            value = self.sorted_values[left]
            distance = abs(value - query_value)
            candidates.append((left, distance, value))
            left -= 1
        
        # Expand right.
        right = insert_pos
        while right < len(self.sorted_values) and len(candidates) < k * 2:
            value = self.sorted_values[right]
            distance = abs(value - query_value)
            candidates.append((right, distance, value))
            right += 1
        
        # Sort by distance and keep top k.
        candidates.sort(key=lambda x: x[1])
        results = []
        
        for idx, distance, value in candidates[:k]:
            id_str = self.ids[idx]
            results.append((id_str, distance, value))
        
        return results
    
    def query_range(self, min_value: float, max_value: float) -> List[Tuple[str, float]]:
        """
        Range query.
        
        Args:
            min_value: Minimum value.
            max_value: Maximum value.
            
        Returns:
            [(id, value), ...] for all points in the range.
        """
        if self.sorted_values is None:
            raise ValueError("Index not built yet")
        
        # Locate range boundaries with binary search.
        left_idx = np.searchsorted(self.sorted_values, min_value, side='left')
        right_idx = np.searchsorted(self.sorted_values, max_value, side='right')
        
        results = []
        for i in range(left_idx, right_idx):
            id_str = self.ids[i]
            value = self.sorted_values[i]
            results.append((id_str, value))
        
        return results
    
    def save(self, save_path: str):
        """Save the index to a file."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Save index data.
        index_data = {
            'sorted_values': self.sorted_values,
            'sorted_indices': self.sorted_indices,
            'ids': self.ids,
            'coordinates': self.coordinates,
            'metadata': self.metadata
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(index_data, f)
        
        # Save readable JSON metadata.
        metadata_path = save_path.replace('.pkl', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)
        
        logger.info(f"1D index saved to {save_path}")
    
    def load(self, load_path: str):
        """Load the index from a file."""
        with open(load_path, 'rb') as f:
            index_data = pickle.load(f)
        
        self.sorted_values = index_data['sorted_values']
        self.sorted_indices = index_data['sorted_indices']
        self.ids = index_data['ids']
        self.coordinates = index_data['coordinates']
        self.metadata = index_data['metadata']
        
        logger.info(f"1D index loaded from {load_path}")
        logger.info(f"Loaded {self.metadata['num_elements']} elements")


class OneDimIndexBuilder:
    """
    Builder wrapper compatible with HNSWIndexBuilder-style callers.
    """
    
    def __init__(self, embed_dim: int):
        if embed_dim != 1:
            raise ValueError(f"OneDimIndexBuilder only supports 1D embeddings, got {embed_dim}")
        self.embed_dim = embed_dim
    
    def build_location_index(self, embeddings: np.ndarray, ids: List[str], 
                           coordinates: np.ndarray, save_path: str) -> Dict:
        """
        Build a one-dimensional location index.
        
        Args:
            embeddings: One-dimensional location embeddings with shape (N, 1).
            ids: Object id list.
            coordinates: Original coordinates with shape (N, 2).
            save_path: Index output path.
            
        Returns:
            Build metadata.
        """
        logger.info(f"Building 1D location index with {len(embeddings)} vectors...")
        
        # Create one-dimensional index.
        index = OneDimIndex()
        stats = index.build(embeddings, ids, coordinates)
        
        # Save index.
        index.save(save_path)
        
        return {
            'index_path': save_path,
            'metadata_path': save_path.replace('.pkl', '_metadata.json'),
            'num_elements': len(embeddings),
            'embed_dim': self.embed_dim,
            'index_type': '1d_sorted',
            'stats': stats
        }


if __name__ == '__main__':
    # Smoke test for the one-dimensional index.
    print("=== One-dimensional index smoke test ===")
    
    # Generate test data.
    np.random.seed(42)
    n_points = 1000
    embeddings = np.random.rand(n_points, 1) * 100
    ids = [f"obj_{i}" for i in range(n_points)]
    coordinates = np.random.rand(n_points, 2) * 10
    
    # Build index.
    builder = OneDimIndexBuilder(embed_dim=1)
    stats = builder.build_location_index(
        embeddings=embeddings,
        ids=ids,
        coordinates=coordinates,
        save_path='/tmp/test_1d_index.pkl'
    )
    
    print(f"Index build complete: {stats}")
    
    # Test queries.
    index = OneDimIndex()
    index.load('/tmp/test_1d_index.pkl')
    
    # KNN query test.
    query_value = 50.0
    results = index.query_knn(query_value, k=5)
    print(f"\nFive nearest neighbors for query value {query_value}:")
    for id_str, distance, value in results:
        print(f"  {id_str}: value={value:.3f}, distance={distance:.3f}")
    
    # Range query test.
    range_results = index.query_range(45.0, 55.0)
    print(f"\nNumber of points in range [45.0, 55.0]: {len(range_results)}")
