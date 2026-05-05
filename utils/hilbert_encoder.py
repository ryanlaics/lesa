"""
Hilbert Encoder for converting 2D coordinates to 1D Hilbert Keys.
Optimized implementation with enhanced error handling and performance.
"""

import numpy as np
import warnings
from typing import Tuple, Union, List
try:
    from numba import jit, njit
except ImportError:
        # Dummy decorators if numba is missing
        def jit(*args, **kwargs):
            def decorator(func):
                return func
            return decorator
        njit = jit()

import math


class HilbertEncoder:
    """
    Converts 2D (longitude, latitude) coordinates to 1D Hilbert Keys.
    
    This encoder normalizes coordinates to [0, 1] range and uses Hilbert curve
    mapping to generate space-filling curve keys that preserve spatial locality.
    
    Features:
    - Optimized Hilbert curve implementation
    - Input validation and error handling
    - Batch processing support
    - Configurable precision
    """
    
    def __init__(self, num_bits: int = 32, 
                 lon_range: Tuple[float, float] = (-180.0, 180.0),
                 lat_range: Tuple[float, float] = (-90.0, 90.0),
                 validate_inputs: bool = True):
        """
        Initialize HilbertEncoder with enhanced validation.
        
        Args:
            num_bits: Number of bits for Hilbert curve (must be even, 16-64)
            lon_range: Longitude range (min_lon, max_lon) for normalization
            lat_range: Latitude range (min_lat, max_lat) for normalization
            validate_inputs: Whether to validate inputs during encoding
        """
        # Input validation
        if not isinstance(num_bits, int) or num_bits < 16 or num_bits > 64:
            raise ValueError("num_bits must be an integer between 16 and 64")
        
        if num_bits % 2 != 0:
            raise ValueError("num_bits must be even for 2D Hilbert curve")
        
        if not isinstance(lon_range, (tuple, list)) or len(lon_range) != 2:
            raise ValueError("lon_range must be a tuple/list of 2 values")
        
        if not isinstance(lat_range, (tuple, list)) or len(lat_range) != 2:
            raise ValueError("lat_range must be a tuple/list of 2 values")
        
        if lon_range[0] >= lon_range[1]:
            raise ValueError("lon_range[0] must be less than lon_range[1]")
        
        if lat_range[0] >= lat_range[1]:
            raise ValueError("lat_range[0] must be less than lat_range[1]")
        
        self.num_bits = num_bits
        self.lon_range = tuple(lon_range)
        self.lat_range = tuple(lat_range)
        self.validate_inputs = validate_inputs
        
        # Calculate derived parameters
        self.bits_per_dim = num_bits // 2
        self.max_coord = (1 << self.bits_per_dim) - 1
        self.max_hilbert_key = (1 << num_bits) - 1
        
        # Precompute normalization factors for efficiency
        self.lon_scale = self.max_coord / (lon_range[1] - lon_range[0])
        self.lat_scale = self.max_coord / (lat_range[1] - lat_range[0])
        self.lon_offset = lon_range[0]
        self.lat_offset = lat_range[0]
        
        # Cache for performance optimization
        self._encoding_cache = {}
        self._cache_enabled = False
        self._max_cache_size = 10000
    
    def enable_caching(self, max_cache_size: int = 10000):
        """Enable coordinate encoding caching for repeated queries."""
        self._cache_enabled = True
        self._max_cache_size = max_cache_size
        self._encoding_cache = {}
    
    def disable_caching(self):
        """Disable coordinate encoding caching."""
        self._cache_enabled = False
        self._encoding_cache = {}
    
    def normalize_coordinates(self, longitude: float, latitude: float) -> Tuple[int, int]:
        """
        Normalize longitude and latitude to integer coordinates with enhanced precision.
        
        Args:
            longitude: Longitude value
            latitude: Latitude value
            
        Returns:
            Tuple of normalized integer coordinates (x, y)
        """
        if self.validate_inputs:
            if not isinstance(longitude, (int, float)):
                raise TypeError("Longitude must be numeric")
            if not isinstance(latitude, (int, float)):
                raise TypeError("Latitude must be numeric")
            
            if not (self.lon_range[0] - 1e-6 <= longitude <= self.lon_range[1] + 1e-6):
                warnings.warn(f"Longitude {longitude} outside range {self.lon_range}")
            
            if not (self.lat_range[0] - 1e-6 <= latitude <= self.lat_range[1] + 1e-6):
                warnings.warn(f"Latitude {latitude} outside range {self.lat_range}")
        
        # Normalize directly into integer grid space to avoid redundant
        # divide/multiply work in the hot path.
        x_float = (longitude - self.lon_offset) * self.lon_scale
        y_float = (latitude - self.lat_offset) * self.lat_scale
        x = min(max(int(x_float + 0.5), 0), self.max_coord)
        y = min(max(int(y_float + 0.5), 0), self.max_coord)
        
        return x, y
    
    def xy_to_hilbert(self, x: int, y: int) -> int:
        """
        Convert 2D coordinates to Hilbert curve index using optimized algorithm.
        
        Args:
            x: X coordinate (normalized integer)
            y: Y coordinate (normalized integer)
            
        Returns:
            Hilbert curve index
        """
        return _xy_to_hilbert_optimized(x, y, self.bits_per_dim)
    
    def encode(self, longitude: float, latitude: float) -> int:
        """
        Encode longitude and latitude to Hilbert key with caching support.
        
        Args:
            longitude: Longitude value
            latitude: Latitude value
            
        Returns:
            Hilbert key (unsigned integer)
        """
        # Check cache first
        if self._cache_enabled:
            cache_key = (round(longitude, 8), round(latitude, 8))  # Round for cache efficiency
            if cache_key in self._encoding_cache:
                return self._encoding_cache[cache_key]
        
        try:
            x, y = self.normalize_coordinates(longitude, latitude)
            hilbert_key = self.xy_to_hilbert(x, y)
            
            # Cache the result
            if self._cache_enabled:
                if len(self._encoding_cache) >= self._max_cache_size:
                    # Remove oldest entries (simple FIFO)
                    keys_to_remove = list(self._encoding_cache.keys())[:self._max_cache_size // 4]
                    for key in keys_to_remove:
                        del self._encoding_cache[key]
                
                self._encoding_cache[cache_key] = hilbert_key
            
            return hilbert_key
            
        except Exception as e:
            raise RuntimeError(f"Failed to encode coordinates ({longitude}, {latitude}): {str(e)}")
    
    def encode_batch(self, coordinates: np.ndarray) -> np.ndarray:
        """
        Encode a batch of coordinates to Hilbert keys with optimized processing.
        
        Args:
            coordinates: Array of shape (N, 2) with [longitude, latitude] pairs
            
        Returns:
            Array of Hilbert keys of shape (N,)
        """
        if not isinstance(coordinates, np.ndarray):
            coordinates = np.array(coordinates)
        
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError("Coordinates must have shape (N, 2)")
        
        if coordinates.size == 0:
            return np.array([], dtype=np.uint64)
        
        try:
            # Batch normalize coordinates, then convert the integer grid points
            # to Hilbert keys in one jitted pass.
            norm_coords = self._normalize_coordinates_batch(coordinates)
            return _xy_batch_to_hilbert_optimized(
                norm_coords[:, 0].astype(np.int64, copy=False),
                norm_coords[:, 1].astype(np.int64, copy=False),
                self.bits_per_dim,
            )
            
        except Exception as e:
            raise RuntimeError(f"Failed to encode coordinate batch: {str(e)}")
    
    def _normalize_coordinates_batch(self, coordinates: np.ndarray) -> np.ndarray:
        """Vectorized coordinate normalization for batch processing."""
        # Project directly into the discrete Hilbert grid.
        x_coords = np.clip(
            (coordinates[:, 0] - self.lon_offset) * self.lon_scale + 0.5,
            0.0,
            float(self.max_coord),
        ).astype(np.int64)
        y_coords = np.clip(
            (coordinates[:, 1] - self.lat_offset) * self.lat_scale + 0.5,
            0.0,
            float(self.max_coord),
        ).astype(np.int64)
        
        return np.column_stack((x_coords, y_coords))
    
    def get_max_hilbert_key(self) -> int:
        """
        Get the maximum possible Hilbert key for this encoder configuration.
        
        Returns:
            Maximum Hilbert key value
        """
        return self.max_hilbert_key
    
    def decode(self, hilbert_key: int) -> Tuple[float, float]:
        """
        Decode Hilbert key back to approximate longitude and latitude.
        
        Note: This is an approximate inverse due to quantization.
        
        Args:
            hilbert_key: Hilbert key to decode
            
        Returns:
            Tuple of (longitude, latitude)
        """
        if not isinstance(hilbert_key, (int, np.integer)):
            raise TypeError("Hilbert key must be an integer")
        
        if hilbert_key < 0 or hilbert_key > self.max_hilbert_key:
            raise ValueError(f"Hilbert key {hilbert_key} outside valid range [0, {self.max_hilbert_key}]")
        
        try:
            x, y = self.hilbert_to_xy(hilbert_key)
            
            # Convert back to normalized coordinates
            norm_lon = x / self.max_coord
            norm_lat = y / self.max_coord
            
            # Denormalize to original range
            longitude = norm_lon * (self.lon_range[1] - self.lon_range[0]) + self.lon_range[0]
            latitude = norm_lat * (self.lat_range[1] - self.lat_range[0]) + self.lat_range[0]
            
            return longitude, latitude
            
        except Exception as e:
            raise RuntimeError(f"Failed to decode Hilbert key {hilbert_key}: {str(e)}")
    
    def hilbert_to_xy(self, hilbert_index: int) -> Tuple[int, int]:
        """
        Convert Hilbert curve index back to 2D coordinates using optimized algorithm.
        
        Args:
            hilbert_index: Hilbert curve index
            
        Returns:
            Tuple of (x, y) coordinates
        """
        return _hilbert_to_xy_optimized(hilbert_index, self.bits_per_dim)
    
    def get_encoder_info(self) -> dict:
        """
        Get comprehensive information about the encoder configuration.
        
        Returns:
            Dictionary with encoder information
        """
        return {
            'num_bits': self.num_bits,
            'bits_per_dimension': self.bits_per_dim,
            'max_coordinate': self.max_coord,
            'max_hilbert_key': self.max_hilbert_key,
            'longitude_range': self.lon_range,
            'latitude_range': self.lat_range,
            'coordinate_precision': 1.0 / self.max_coord,
            'validate_inputs': self.validate_inputs,
            'cache_enabled': self._cache_enabled,
            'cache_size': len(self._encoding_cache) if self._cache_enabled else 0,
            'max_cache_size': self._max_cache_size
        }


# Optimized Hilbert curve functions using Numba for performance
@njit
def _xy_to_hilbert_optimized(x: int, y: int, bits_per_dim: int) -> int:
    """Optimized XY to Hilbert conversion using Numba JIT compilation."""
    hilbert_index = 0
    n = 1 << bits_per_dim
    
    s = n >> 1
    while s > 0:
        rx = (x & s) > 0
        ry = (y & s) > 0
        hilbert_index += s * s * ((3 * rx) ^ ry)
        
        # Rotate coordinates
        if ry == 0:
            if rx == 1:
                x = n - 1 - x
                y = n - 1 - y
            # Swap x and y
            x, y = y, x
        
        s >>= 1
    
    return hilbert_index


@njit
def _xy_batch_to_hilbert_optimized(xs: np.ndarray, ys: np.ndarray, bits_per_dim: int) -> np.ndarray:
    """Batch XY to Hilbert conversion without a Python-level loop."""
    out = np.empty(xs.shape[0], dtype=np.uint64)
    for i in range(xs.shape[0]):
        out[i] = np.uint64(_xy_to_hilbert_optimized(int(xs[i]), int(ys[i]), bits_per_dim))
    return out


@njit
def _hilbert_to_xy_optimized(hilbert_index: int, bits_per_dim: int) -> Tuple[int, int]:
    """Optimized Hilbert to XY conversion using Numba JIT compilation."""
    n = 1 << bits_per_dim
    x = y = 0
    t = hilbert_index
    
    s = 1
    while s < n:
        rx = 1 & (t >> 1)
        ry = 1 & (t ^ rx)
        
        # Rotate coordinates
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            # Swap x and y
            x, y = y, x
        
        x += s * rx
        y += s * ry
        t >>= 2
        s <<= 1
    
    return x, y


def test_hilbert_encoder():
    """Enhanced test function for HilbertEncoder."""
    print("Testing HilbertEncoder...")
    
    # Test different configurations
    for num_bits in [16, 32, 48]:
        print(f"\nTesting with {num_bits} bits:")
        encoder = HilbertEncoder(num_bits=num_bits)
        
        # Test single coordinate
        lon, lat = -74.006, 40.7128  # New York City
        hilbert_key = encoder.encode(lon, lat)
        decoded_lon, decoded_lat = encoder.decode(hilbert_key)
        
        print(f"  Original: ({lon}, {lat})")
        print(f"  Hilbert Key: {hilbert_key}")
        print(f"  Decoded: ({decoded_lon:.6f}, {decoded_lat:.6f})")
        print(f"  Error: ({abs(lon - decoded_lon):.6f}, {abs(lat - decoded_lat):.6f})")
    
    # Test batch encoding
    encoder = HilbertEncoder(num_bits=32)
    encoder.enable_caching()
    
    coords = np.array([
        [-74.006, 40.7128],   # NYC
        [-118.2437, 34.0522], # LA
        [2.3522, 48.8566],    # Paris
        [139.6917, 35.6895],  # Tokyo
        [-43.1729, -22.9068], # Rio
    ])
    
    print(f"\nBatch encoding test:")
    keys = encoder.encode_batch(coords)
    for i, (coord, key) in enumerate(zip(coords, keys)):
        decoded = encoder.decode(key)
        print(f"  {coord} -> {key} -> {decoded}")
    
    # Performance test
    print(f"\nPerformance test:")
    import time
    
    # Generate random coordinates
    np.random.seed(42)
    test_coords = np.random.uniform([-180, -90], [180, 90], (10000, 2))
    
    # Test batch encoding performance
    start_time = time.time()
    batch_keys = encoder.encode_batch(test_coords)
    batch_time = time.time() - start_time
    
    # Test individual encoding performance
    start_time = time.time()
    individual_keys = [encoder.encode(coord[0], coord[1]) for coord in test_coords]
    individual_time = time.time() - start_time
    
    print(f"  Batch encoding: {batch_time:.4f}s for 10k coordinates")
    print(f"  Individual encoding: {individual_time:.4f}s for 10k coordinates")
    print(f"  Speedup: {individual_time / batch_time:.2f}x")
    
    # Verify results are identical
    assert np.array_equal(batch_keys, individual_keys), "Batch and individual results differ!"
    print(f"  ✓ Results verified identical")
    
    # Test encoder info
    print(f"\nEncoder info:")
    info = encoder.get_encoder_info()
    for key, value in info.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    test_hilbert_encoder()
