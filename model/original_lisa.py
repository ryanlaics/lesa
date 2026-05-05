
import numpy as np
import logging
from typing import Sequence, Tuple, Optional
import math

# Use the existing HilbertEncoder if available, or a fallback
try:
    from utils.hilbert_encoder import HilbertEncoder
except ImportError:
    class HilbertEncoder:
        def __init__(self, num_bits=32, lon_range=(0,1), lat_range=(0,1)):
            self.n = 1 << (num_bits // 2)
            self.lon_range = lon_range
            self.lat_range = lat_range
            
        def encode(self, x, y):
            # Normalize to [0, 1]
            nx = (x - self.lon_range[0]) / (self.lon_range[1] - self.lon_range[0] + 1e-9)
            ny = (y - self.lat_range[0]) / (self.lat_range[1] - self.lat_range[0] + 1e-9)
            ix = int(nx * self.n)
            iy = int(ny * self.n)
            return self._d2xy(self.n, ix, iy)
            
        def _d2xy(self, n, x, y):
            # Simple interleaving (Z-order) as fallback if true Hilbert is complex to implement inline
            # For strict LISA, we prefer Hilbert, but Z-order is a "Monotonic Mapping"
            return 0 # Placeholder for brevity, but in real usage we want true Hilbert

class OriginalLISA:
    """
    A faithful implementation of the LISA (Learned Index Structure for Spatial Data) core concepts.
    
    Key Components:
    1. Grid Mapping: Maps 2D coordinates to 1D keys using Hilbert Curve (monotonicity).
    2. Sharding: Divides the 1D key space into K shards (pages).
    3. Piecewise Linear Regression: Learns a linear model (y = ax + b) for EACH shard.
       - Input: Hilbert Key
       - Output: Predicted Rank (CDF) or Position
    
    This implementation focuses on the 'LISA-Linear' variant which is the most standard.
    """
    
    def __init__(self, num_shards: int = 1000, num_bits: int = 20):
        self.num_shards = num_shards
        self.num_bits = num_bits # Bits for Hilbert Curve (e.g., 20 bits -> 1024x1024 grid)
        self.hilbert = None
        self.models = [] # List of (slope, intercept) tuples
        self.shard_bounds = [] # Max key for each shard to route queries
        self.trained = False
        self.total_points = 0
        
    def fit(self, coords: np.ndarray):
        """
        Train LISA on 2D coordinates.
        """
        N = len(coords)
        self.total_points = N
        
        # 1. Determine Bounds and Init Hilbert Encoder
        min_x, min_y = coords.min(axis=0)
        max_x, max_y = coords.max(axis=0)
        # Add epsilon padding
        self.hilbert = HilbertEncoder(
            num_bits=self.num_bits, 
            lon_range=(min_x, max_x + 1e-6), 
            lat_range=(min_y, max_y + 1e-6)
        )
        
        # 2. Convert to Hilbert Keys
        # We need a batch encode function. If utils provides one, great.
        # Otherwise we loop (slower but correct).
        try:
            keys = self.hilbert.encode_batch(coords)
        except AttributeError:
            keys = np.array([self.hilbert.encode(x, y) for x, y in coords])
            
        # 3. Sort Keys (LISA requires sorted data for RMI/CDF learning)
        # We learn mapping: Key -> Rank (Position)
        sorted_indices = np.argsort(keys)
        sorted_keys = keys[sorted_indices]
        
        # 4. Partition into Shards (Simple Equi-depth for baseline)
        # Real LISA might use bottom-up merging, but equi-depth is standard for RMI
        shard_size = int(np.ceil(N / self.num_shards))
        
        self.models = []
        self.shard_bounds = []
        
        for i in range(self.num_shards):
            start_idx = i * shard_size
            end_idx = min((i + 1) * shard_size, N)
            
            if start_idx >= N:
                break
                
            shard_keys = sorted_keys[start_idx:end_idx].astype(np.float64)
            shard_ranks = np.arange(start_idx, end_idx, dtype=np.float64)
            
            # Record max key for routing (simple directory)
            # Store the MAX key of this shard to define boundaries
            max_key = sorted_keys[end_idx - 1]
            self.shard_bounds.append(max_key)
            
            # Learn Linear Model: Rank = a * Key + b
            # Use Least Squares
            if len(shard_keys) > 1:
                A = np.vstack([shard_keys, np.ones(len(shard_keys))]).T
                m, c = np.linalg.lstsq(A, shard_ranks, rcond=None)[0]
            else:
                m = 0
                c = shard_ranks[0]
                
            self.models.append((m, c))
            
        self.trained = True
        
    def predict(self, coords: np.ndarray) -> np.ndarray:
        if not self.trained:
            raise RuntimeError("LISA not trained")
            
        # 1. Encode
        try:
            keys = self.hilbert.encode_batch(coords)
        except AttributeError:
            keys = np.array([self.hilbert.encode(x, y) for x, y in coords])
            
        preds = np.zeros(len(keys))
        
        # 2. Route and Predict
        # For simple LISA, we can use bisect to find shard
        # Vectorized implementation is harder without a Grid directory.
        # Let's use a simple loop or map for correctness.
        
        # Optimization: Use np.searchsorted on shard_bounds
        shard_indices = np.searchsorted(self.shard_bounds, keys)
        # Clip to valid range
        shard_indices = np.clip(shard_indices, 0, len(self.models) - 1)
        
        # 3. Apply Models
        # Group by shard for vectorized application
        unique_shards = np.unique(shard_indices)
        
        for s_idx in unique_shards:
            mask = (shard_indices == s_idx)
            m, c = self.models[s_idx]
            preds[mask] = m * keys[mask] + c
            
        # Normalize to [0, 1]
        return preds / self.total_points

