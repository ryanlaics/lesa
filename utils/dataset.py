#!/usr/bin/env python3
"""
Dataset classes for GeoIndexer training.
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from .data_processing import GeometryProcessor
import logging

logger = logging.getLogger(__name__)


def _resolve_shape_apply_pca(shape_apply_pca, geom_type: str) -> bool:
    if isinstance(shape_apply_pca, dict):
        gt = str(geom_type).lower()
        if gt in shape_apply_pca:
            return bool(shape_apply_pca[gt])
        return bool(shape_apply_pca.get("__default__", True))
    return bool(shape_apply_pca)

class OSMDataset(Dataset):
    """
    Unified geometry-object dataset for shape, location, and contrastive training.
    """
    
    def __init__(self, data_dir, split='train', geometry_processor=None, 
                 dataset_type='general', img_size=64, noise_std=0.0001, 
                 max_shift_meters=100.0, data_file=None, normalize_coords=True,
                 shape_apply_pca=True, **kwargs):
        """
        Args:
            data_dir: Dataset directory.
            split: Dataset split ('train', 'val', 'test').
            geometry_processor: Geometry processor instance.
            dataset_type: Dataset type ('general', 'shape', 'location').
            img_size: Image size for shape training.
            noise_std: Gaussian noise standard deviation for location training.
            max_shift_meters: Maximum spatial shift for location training.
            data_file: Optional custom data file name, e.g., 'mini_train.jsonl'.
            normalize_coords: Whether to normalize coordinates; default is True.
        """
        self.data_dir = data_dir
        self.split = split
        self.dataset_type = dataset_type
        self.img_size = img_size
        self.noise_std = noise_std
        self.max_shift_meters = max_shift_meters
        self.normalize_coords = normalize_coords
        self.shape_apply_pca = bool(shape_apply_pca)
        
        # Initialize processor.
        if geometry_processor is None:
            if dataset_type == 'shape':
                # Load global statistics for shape training when available.
                stats_file = os.path.join(data_dir, 'global_stats.json')
                if os.path.exists(stats_file):
                    with open(stats_file, 'r') as f:
                        global_stats = json.load(f)
                    self.geometry_processor = GeometryProcessor(img_size=img_size, global_stats=global_stats)
                else:
                    self.geometry_processor = GeometryProcessor(img_size=img_size)
            else:
                self.geometry_processor = GeometryProcessor()
        else:
            self.geometry_processor = geometry_processor
        
        # Location-training specific setup.
        if dataset_type == 'location':
            self.hilbert_encoder = None
        
        # Load data.
        if data_file:
            # Use a custom data file.
            data_file_path = os.path.join(data_dir, data_file)
        else:
            # Use the default split file.
            data_file_path = os.path.join(data_dir, f"{split}.jsonl")
        
        self.items = []
        self.coordinates = []
        self.hilbert_keys = []
        
        if os.path.exists(data_file_path):
            with open(data_file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line.strip())
                        
                        # Filter data by dataset type.
                        if dataset_type == 'shape':
                            # Shape training excludes point geometries.
                            if item['type'] != 'point' and len(item['coords']) > 1:
                                self.items.append(item)
                        elif dataset_type == 'location':
                            # Location training keeps all geometry types.
                            self.items.append(item)
                            self.coordinates.append(item['centroid'])
                        else:
                            # General mode keeps all geometry types.
                            self.items.append(item)
        
        # Location-training statistics.
        if dataset_type == 'location' and self.coordinates:
            # Compute coordinate bounds and statistics.
            coords_array = np.array(self.coordinates)
            self.bounds = (
                float(coords_array[:, 0].min()),
                float(coords_array[:, 1].min()),
                float(coords_array[:, 0].max()),
                float(coords_array[:, 1].max())
            )
            
            # Compute normalization parameters.
            if self.normalize_coords:
                self.coord_mean = np.mean(coords_array, axis=0)
                self.coord_std = np.std(coords_array, axis=0)
                # Avoid division by zero.
                self.coord_std = np.where(self.coord_std == 0, 1.0, self.coord_std)
                
                logger.info(f"Coordinate bounds: {self.bounds}")
                logger.info(f"Coordinate mean: {self.coord_mean}")
                logger.info(f"Coordinate std: {self.coord_std}")
            else:
                logger.info(f"Coordinate bounds: {self.bounds}")
        
        logger.info(f"Loaded {len(self.items)} {dataset_type} items from {data_file_path}")

    def __len__(self):
        return len(self.items)
    
    def normalize_coordinates(self, coords):
        """Normalize coordinates to a standard normal scale."""
        if not self.normalize_coords or not hasattr(self, 'coord_mean'):
            return coords
        return (coords - self.coord_mean) / self.coord_std
    
    def denormalize_coordinates(self, coords):
        """Map normalized coordinates back to the original scale."""
        if not self.normalize_coords or not hasattr(self, 'coord_mean'):
            return coords
        return coords * self.coord_std + self.coord_mean
    
    def augment_coordinates(self, coords):
        """
        Apply coordinate augmentation.

        This method assumes the input coordinates are already normalized.
        """
        if self.split != 'train':
            return coords
        
        # Add Gaussian noise in normalized coordinate space.
        noise = np.random.normal(0, self.noise_std, coords.shape)
        coords_noisy = coords + noise
        
        # Add spatial shift in normalized coordinate space.
        # Convert meter-level shifts to normalized-coordinate shifts.
        if hasattr(self, 'coord_std'):
            # Convert meter-level shifts to standard-deviation units.
            shift_std = self.max_shift_meters / self.coord_std
            shift = np.random.uniform(-shift_std, shift_std, coords.shape)
        else:
            # Fall back to the original scale when normalization is unavailable.
            shift = np.random.uniform(-self.max_shift_meters, self.max_shift_meters, coords.shape)
        
        coords_shifted = coords_noisy + shift
        
        return coords_shifted
    
    def __getitem__(self, idx):
        item = self.items[idx]
        
        if self.dataset_type == 'shape':
            # Shape training returns one rendered view.
            apply_pca = _resolve_shape_apply_pca(self.shape_apply_pca, item.get('type', 'polygon'))
            processed = self.geometry_processor.process_geometry(
                item,
                apply_pca=apply_pca,
                apply_rotation=False,
            )
            image = torch.from_numpy(processed['image']).float()
            
            # Ensure channel dimension (1, H, W).
            if image.dim() == 2:
                image = image.unsqueeze(0)
            
            return {
                'image': image,
                'geometry_type': item['type'],
                'osm_id': item.get('id', f"shape_{idx}"),
                'index': idx,
                'item': item
            }
            
        elif self.dataset_type == 'location':
            # Location training.
            coords = np.array(item['centroid'])
            
            # Normalize coordinates.
            coords_normalized = self.normalize_coordinates(coords)
            
            # Augment in normalized coordinate space.
            coords_augmented = self.augment_coordinates(coords_normalized)
            
            return {
                'coordinates': torch.tensor(coords_normalized, dtype=torch.float32),
                'coordinates_augmented': torch.tensor(coords_augmented, dtype=torch.float32),
                'geometry_type': item['type'],
                'osm_id': item.get('id', f"location_{idx}"),
                'index': idx
            }
            
        else:
            # General mode for contrastive learning.
            coords = item['coords']
            if len(coords) == 0:
                coords_view1 = torch.zeros((1, 2), dtype=torch.float32)
                coords_view2 = torch.zeros((1, 2), dtype=torch.float32)
            else:
                coords_view1 = torch.tensor(coords, dtype=torch.float32)
                if self.split == 'train' and len(coords) > 1:
                    # Use stronger augmentation during training.
                    coords_np = coords_view1.numpy()
                    coords_augmented = self.geometry_processor.apply_composite_augmentations(
                        coords_np,
                        geom_type=item.get("type", "polyline"),
                    )
                    coords_view2 = torch.tensor(coords_augmented, dtype=torch.float32)
                elif len(coords) > 1:
                    # Use light validation-time augmentation so the two views differ slightly.
                    coords_np = coords_view1.numpy()
                    coords_augmented = self.geometry_processor.augment_jitter(coords_np, strength=0.001)
                    coords_view2 = torch.tensor(coords_augmented, dtype=torch.float32)
                else:
                    coords_view2 = coords_view1.clone()
            
            return {
                'geometry_type': item.get("type"),
                'osm_id': item.get('id', f'{item.get("type")}_{idx}'),
                'coords_view1': coords_view1,
                'coords_view2': coords_view2,
                'index': idx
            }
    
    def get_statistics(self):
        """
        Get dataset statistics.
        
        Returns:
            dict: Dataset statistics
        """
        geometry_types = [item['type'] for item in self.items]
        type_counts = {}
        for geo_type in geometry_types:
            type_counts[geo_type] = type_counts.get(geo_type, 0) + 1
        
        centroids = np.array([item['centroid'] for item in self.items])
        coord_stats = {
            'mean': np.mean(centroids, axis=0).tolist(),
            'std': np.std(centroids, axis=0).tolist(),
            'min': np.min(centroids, axis=0).tolist(),
            'max': np.max(centroids, axis=0).tolist()
        }
        
        result = {
            'total_samples': len(self),
            'geometry_type_counts': type_counts,
            'coordinate_statistics': coord_stats,
            'dataset_type': self.dataset_type
        }
        
        if hasattr(self, 'bounds'):
            result['coordinate_bounds'] = self.bounds
            
        return result

# Backward-compatible aliases.
LocationDataset = OSMDataset
ShapeDataset = OSMDataset
