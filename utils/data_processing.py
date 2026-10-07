"""Geometry canonicalization, rasterization and denoising perturbations."""
import logging
from typing import List, Dict, Tuple, Optional
import numpy as np
import cv2
_CV2_AVAILABLE = True

class GeometryProcessor:
    """
    Geometry object processor for normalization, PCA alignment, and rendering.
    """

    def __init__(self, img_size: int=64, global_stats: Optional[Dict]=None):
        self.img_size = img_size
        self.global_stats = global_stats or {'mx': 0, 'my': 0, 'sx': 1, 'sy': 1}

    def global_normalize(self, centroid: List[float]) -> List[float]:
        """
        Normalize centroid coordinates using global statistics.
        
        Args:
            centroid: Centroid coordinates [x, y].
        
        Returns:
            Normalized centroid coordinates.
        """
        mx, my = (self.global_stats['mx'], self.global_stats['my'])
        sx, sy = (self.global_stats['sx'], self.global_stats['sy'])
        normalized_x = (centroid[0] - mx) / sx
        normalized_y = (centroid[1] - my) / sy
        return [normalized_x, normalized_y]

    def pca_align_only(self, coords: np.ndarray) -> np.ndarray:
        """
        Align geometry to principal axes with PCA, without range normalization.
        
        Args:
            coords: Input coordinate array with shape (N, 2).
            
        Returns:
            Aligned coordinate array preserving the original scale.
        """
        if len(coords) < 2:
            return coords - np.mean(coords, axis=0) if len(coords) > 0 else coords
        centered_coords = coords - np.mean(coords, axis=0)
        cov_matrix = np.cov(centered_coords.T)
        if np.isscalar(cov_matrix) or cov_matrix.ndim == 0:
            return centered_coords
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        except np.linalg.LinAlgError:
            return centered_coords
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        if eigenvectors[0, 0] < 0:
            eigenvectors[:, 0] = -eigenvectors[:, 0]
        cross_product = np.cross(eigenvectors[:, 0], eigenvectors[:, 1])
        if np.isscalar(cross_product):
            if cross_product < 0:
                eigenvectors[:, 1] = -eigenvectors[:, 1]
        elif np.any(cross_product < 0):
            eigenvectors[:, 1] = -eigenvectors[:, 1]
        aligned_coords = centered_coords @ eigenvectors
        return aligned_coords

    def normalize_to_unit_range(self, coords: np.ndarray) -> np.ndarray:
        """
        Normalize coordinates to [-1, 1] using the bounding-box radius.
        
        Args:
            coords: Input coordinate array with shape (N, 2).
            
        Returns:
            Normalized coordinate array.
        """
        if len(coords) == 0:
            return coords
        coords = np.asarray(coords, dtype=np.float32)
        x_coords, y_coords = (coords[:, 0], coords[:, 1])
        x_min, x_max = (float(x_coords.min()), float(x_coords.max()))
        y_min, y_max = (float(y_coords.min()), float(y_coords.max()))
        center_x = (x_min + x_max) / 2.0
        center_y = (y_min + y_max) / 2.0
        span_x = max(x_max - x_min, 1e-06)
        span_y = max(y_max - y_min, 1e-06)
        radius = max(span_x, span_y) / 2.0
        normalized = np.empty_like(coords, dtype=np.float32)
        normalized[:, 0] = (coords[:, 0] - center_x) / radius
        normalized[:, 1] = (coords[:, 1] - center_y) / radius
        normalized = np.clip(normalized, -1.0, 1.0)
        return normalized

    def _coords_to_pixels(self, coords: np.ndarray) -> np.ndarray:
        """
        Convert normalized coordinates to pixel coordinates.
        
        Args:
            coords: Normalized coordinates in [-1, 1].
            
        Returns:
            Pixel coordinate array.
        """
        normalized = (coords + 1) * 0.5
        pixels = np.zeros_like(normalized, dtype=np.int32)
        pixels[:, 0] = np.clip(normalized[:, 0] * (self.img_size - 1), 0, self.img_size - 1)
        pixels[:, 1] = np.clip((1 - normalized[:, 1]) * (self.img_size - 1), 0, self.img_size - 1)
        return pixels

    def _draw_polyline(self, canvas: np.ndarray, pixels: np.ndarray):
        """Draw a polyline on the canvas, with a NumPy fallback when cv2 is unavailable."""

        def draw_line_np(img: np.ndarray, p0: Tuple[int, int], p1: Tuple[int, int], color: int=255, thickness: int=1):
            x0, y0 = (int(p0[0]), int(p0[1]))
            x1, y1 = (int(p1[0]), int(p1[1]))
            dx = abs(x1 - x0)
            dy = -abs(y1 - y0)
            sx = 1 if x0 < x1 else -1
            sy = 1 if y0 < y1 else -1
            err = dx + dy
            while True:
                for tx in range(-(thickness // 2), thickness // 2 + 1):
                    for ty in range(-(thickness // 2), thickness // 2 + 1):
                        xi = x0 + tx
                        yi = y0 + ty
                        if 0 <= xi < img.shape[1] and 0 <= yi < img.shape[0]:
                            img[yi, xi] = color
                if x0 == x1 and y0 == y1:
                    break
                e2 = 2 * err
                if e2 >= dy:
                    err += dy
                    x0 += sx
                if e2 <= dx:
                    err += dx
                    y0 += sy
        if _CV2_AVAILABLE:
            for i in range(len(pixels) - 1):
                pt1 = tuple(pixels[i])
                pt2 = tuple(pixels[i + 1])
                cv2.line(canvas, pt1, pt2, color=255, thickness=1)
        else:
            for i in range(len(pixels) - 1):
                p0 = tuple(pixels[i])
                p1 = tuple(pixels[i + 1])
                draw_line_np(canvas, p0, p1, color=255, thickness=1)

    def _draw_polygon(self, canvas: np.ndarray, pixels: np.ndarray, draw_outline: bool=False):
        """Draw a polygon on the canvas; by default only the interior is filled."""
        if _CV2_AVAILABLE:
            cv2.fillPoly(canvas, [pixels], color=150)
            if draw_outline:
                cv2.polylines(canvas, [pixels], isClosed=True, color=255, thickness=1)
            return
        xs = pixels[:, 0].astype(int)
        ys = pixels[:, 1].astype(int)
        min_x, max_x = (max(0, xs.min()), min(canvas.shape[1] - 1, xs.max()))
        min_y, max_y = (max(0, ys.min()), min(canvas.shape[0] - 1, ys.max()))
        poly = [(int(x), int(y)) for x, y in pixels]

        def point_in_poly(x: int, y: int, poly_pts: List[Tuple[int, int]]) -> bool:
            inside = False
            n = len(poly_pts)
            for i in range(n - 1):
                x0, y0 = poly_pts[i]
                x1, y1 = poly_pts[i + 1]
                cond = (y0 > y) != (y1 > y)
                if cond:
                    xinters = x0 + (y - y0) * (x1 - x0) / (y1 - y0 + 1e-12)
                    if xinters > x:
                        inside = not inside
            return inside
        for yy in range(min_y, max_y + 1):
            for xx in range(min_x, max_x + 1):
                if point_in_poly(xx, yy, poly):
                    canvas[yy, xx] = max(canvas[yy, xx], 150)

    def _draw_pointcloud(self, canvas: np.ndarray, pixels: np.ndarray):
        """Draw a point cloud on the canvas."""

        def draw_circle_np(img: np.ndarray, cx: int, cy: int, r: int=1, color: int=255):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if dx * dx + dy * dy <= r * r:
                        x = cx + dx
                        y = cy + dy
                        if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                            img[y, x] = color
        for pixel in pixels:
            if len(pixel) >= 2:
                x, y = (int(pixel[0]), int(pixel[1]))
                if 0 <= x < self.img_size and 0 <= y < self.img_size:
                    if _CV2_AVAILABLE:
                        cv2.circle(canvas, (x, y), 1, 255, -1)
                    else:
                        draw_circle_np(canvas, x, y, 1, 255)
                    for dx in [-1, 0, 1]:
                        for dy in [-1, 0, 1]:
                            nx, ny = (x + dx, y + dy)
                            if 0 <= nx < self.img_size and 0 <= ny < self.img_size and (dx != 0 or dy != 0):
                                canvas[ny, nx] = min(255, canvas[ny, nx] + 64)

    def _shape_scale(self, coords: np.ndarray) -> float:
        if len(coords) == 0:
            return 1.0
        bbox_size = np.max(coords, axis=0) - np.min(coords, axis=0)
        return float(max(np.max(bbox_size), 1e-06))

    def augment_vertex_jitter(self, coords: np.ndarray, sigma_rel: float=0.01) -> np.ndarray:
        """Jitter vertices to mimic measurement and quantization noise."""
        coords = np.asarray(coords, dtype=np.float32)
        if len(coords) == 0 or sigma_rel <= 0:
            return coords
        sigma = self._shape_scale(coords) * float(sigma_rel)
        noise = np.random.normal(0.0, sigma, size=coords.shape).astype(np.float32)
        return coords + noise

    def augment_vertex_split(self, coords: np.ndarray, geom_type: str, jitter_rel: float=0.02) -> np.ndarray:
        """Replace one vertex with two nearby vertices to mimic registration variation."""
        coords = np.asarray(coords, dtype=np.float32)
        n = len(coords)
        if n < 3:
            return coords
        is_polygon = str(geom_type).lower() == 'polygon'
        if is_polygon:
            candidates = np.arange(n, dtype=np.int64)
        else:
            candidates = np.arange(1, n - 1, dtype=np.int64)
        if candidates.size == 0:
            return coords
        idx = int(np.random.choice(candidates))
        prev_idx = (idx - 1) % n if is_polygon else idx - 1
        next_idx = (idx + 1) % n if is_polygon else idx + 1
        prev_pt = coords[prev_idx]
        cur_pt = coords[idx]
        next_pt = coords[next_idx]
        tangent = next_pt - prev_pt
        tangent_norm = float(np.linalg.norm(tangent))
        if tangent_norm <= 1e-08:
            tangent = next_pt - cur_pt
            tangent_norm = float(np.linalg.norm(tangent))
        if tangent_norm <= 1e-08:
            tangent = np.array([1.0, 0.0], dtype=np.float32)
            tangent_norm = 1.0
        tangent = tangent / tangent_norm
        normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
        scale = self._shape_scale(coords) * float(jitter_rel)
        tangent_step = np.random.uniform(0.15, 0.35) * scale
        normal_step = np.random.normal(0.0, 0.15 * scale)
        p1 = cur_pt - tangent * tangent_step + normal * normal_step
        p2 = cur_pt + tangent * tangent_step - normal * normal_step
        return np.concatenate([coords[:idx], p1[None], p2[None], coords[idx + 1:]], axis=0)

    def augment_edge_split(self, coords: np.ndarray, geom_type: str, jitter_rel: float=0.01, max_insertions: int=1) -> np.ndarray:
        """Insert interpolated points along edges to mimic different sampling densities."""
        coords = np.asarray(coords, dtype=np.float32)
        n = len(coords)
        if n < 2 or max_insertions <= 0:
            return coords
        is_polygon = str(geom_type).lower() == 'polygon'
        num_edges = n if is_polygon else n - 1
        if num_edges <= 0:
            return coords
        num_insertions = min(int(max_insertions), num_edges)
        chosen_edges = np.random.choice(np.arange(num_edges), size=num_insertions, replace=False)
        out = coords.copy()
        shape_scale = self._shape_scale(coords) * float(jitter_rel)
        for edge_idx in sorted(chosen_edges.tolist(), reverse=True):
            next_idx = (edge_idx + 1) % len(out) if is_polygon else edge_idx + 1
            if next_idx >= len(out):
                continue
            p0 = out[edge_idx]
            p1 = out[next_idx]
            t = float(np.random.uniform(0.3, 0.7))
            mid = (1.0 - t) * p0 + t * p1
            edge_vec = p1 - p0
            edge_norm = float(np.linalg.norm(edge_vec))
            if edge_norm > 1e-08:
                tangent = edge_vec / edge_norm
                normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
                mid = mid + normal * np.random.normal(0.0, 0.5 * shape_scale)
                mid = mid + tangent * np.random.normal(0.0, 0.25 * shape_scale)
            insert_at = next_idx if not is_polygon or next_idx != 0 else len(out)
            out = np.insert(out, insert_at, mid.astype(np.float32), axis=0)
        return out.astype(np.float32)

    def apply_composite_augmentations(self, coords: np.ndarray, geom_type: str='polyline', apply_prob: float=0.5, jitter_rel: float=0.01, vsplit_jitter_rel: float=0.02, esplit_jitter_rel: float=0.01, max_edge_splits: int=1) -> np.ndarray:
        """CGE geometry corruption: vertex jitter, vertex split, and edge split."""
        coords = np.asarray(coords, dtype=np.float32)
        if len(coords) == 0:
            return coords
        if apply_prob <= 0 or np.random.rand() >= float(apply_prob):
            return coords
        augmented = self.augment_vertex_jitter(coords, sigma_rel=jitter_rel)
        augmented = self.augment_vertex_split(augmented, geom_type=geom_type, jitter_rel=vsplit_jitter_rel)
        augmented = self.augment_edge_split(augmented, geom_type=geom_type, jitter_rel=esplit_jitter_rel, max_insertions=max_edge_splits)
        return augmented.astype(np.float32)

    def canonicalize_geometry(self, coords: np.ndarray, apply_pca: bool=True) -> np.ndarray:
        """Center the geometry, optionally apply PCA, and scale to [-1, 1]^2."""
        coords = np.asarray(coords, dtype=np.float32)
        if len(coords) == 0:
            return coords
        if apply_pca:
            aligned_coords = self.pca_align_only(coords)
        else:
            aligned_coords = coords - np.mean(coords, axis=0)
        return self.normalize_to_unit_range(aligned_coords.astype(np.float32))

    def render_geometry_single_channel(self, coords: np.ndarray, geom_type: str) -> np.ndarray:
        """
        Render a geometry as a single-channel grayscale image.

        Only polygon interiors and polyline strokes are rendered; vertices and
        polygon outlines are omitted.
        """
        canvas = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        geom_type_lower = geom_type.lower()
        if len(coords) > 0:
            pixels = self._coords_to_pixels(coords)
            if geom_type_lower == 'linestring' or geom_type_lower == 'polyline':
                self._draw_polyline(canvas, pixels)
            elif geom_type_lower == 'polygon':
                self._draw_polygon(canvas, pixels, draw_outline=False)
            elif geom_type_lower == 'point':
                center = int(self.img_size // 2)
                if _CV2_AVAILABLE:
                    cv2.circle(canvas, (center, center), 3, 255, -1)
                else:
                    for dy in range(-3, 4):
                        for dx in range(-3, 4):
                            if dx * dx + dy * dy <= 9:
                                x = center + dx
                                y = center + dy
                                if 0 <= x < self.img_size and 0 <= y < self.img_size:
                                    canvas[y, x] = 255
            elif geom_type_lower == 'pointcloud':
                self._draw_pointcloud(canvas, pixels)
        elif geom_type_lower == 'point':
            center = int(self.img_size // 2)
            if _CV2_AVAILABLE:
                cv2.circle(canvas, (center, center), 3, 255, -1)
            else:
                for dy in range(-3, 4):
                    for dx in range(-3, 4):
                        if dx * dx + dy * dy <= 9:
                            x = center + dx
                            y = center + dy
                            if 0 <= x < self.img_size and 0 <= y < self.img_size:
                                canvas[y, x] = 255
        return canvas

    def process_geometry(self, geom_data: Dict, apply_pca: bool=True, apply_rotation: bool=False, coords_override: Optional[np.ndarray]=None) -> Dict:
        """Run the full deterministic preprocessing pipeline for one geometry."""
        geom_type = geom_data['type']
        raw_coords = coords_override if coords_override is not None else geom_data['coords']
        coords = np.asarray(raw_coords, dtype=np.float32)
        centroid = geom_data['centroid']
        normalized_centroid = self.global_normalize(centroid)
        if geom_type == 'point':
            processed_image = self.render_geometry_single_channel(np.array([]), 'point')
        else:
            local_coords = self.canonicalize_geometry(coords, apply_pca=apply_pca)
            processed_image = self.render_geometry_single_channel(local_coords, geom_type)
        return {'id': geom_data['id'], 'type': geom_type, 'image': processed_image.astype(np.float32) / 255.0, 'location': normalized_centroid, 'original_coords': coords.tolist(), 'bbox': geom_data['bbox'], 'tags': geom_data.get('tags', {})}
