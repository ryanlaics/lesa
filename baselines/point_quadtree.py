import numpy as np
from dataclasses import dataclass
@dataclass
class Node:
    bounds: tuple[float, float, float, float]
    begin: int
    end: int
    children: tuple[int, ...] = ()

class PythonPointQuadtree:
    def __init__(self, locations, leaf_capacity=64, max_depth=20):
        self.locations = np.ascontiguousarray(locations, dtype=np.float32)
        if self.locations.ndim != 2 or self.locations.shape[1] != 2:
            raise ValueError("Expected N x 2 point coordinates")
        if leaf_capacity < 1 or max_depth < 1 or not np.isfinite(self.locations).all():
            raise ValueError("Invalid tree parameters or coordinates")
        self.leaf_capacity, self.max_depth = leaf_capacity, max_depth
        self.order = np.arange(len(self.locations), dtype=np.int32)
        self.nodes = []
        self.root = None
        if len(self.locations):
            lo = self.locations.min(axis=0) - np.float32(1e-6)
            hi = self.locations.max(axis=0) + np.float32(1e-6)
            self.root = self._build(0, len(self.order), tuple(float(x) for x in (*lo, *hi)), 0)

    def _build(self, begin, end, bounds, depth):
        node_id = len(self.nodes)
        node = Node(bounds, begin, end)
        self.nodes.append(node)
        if end - begin <= self.leaf_capacity or depth >= self.max_depth:
            return node_id
        x0, y0, x1, y1 = bounds
        mx = float((np.float32(x0) + np.float32(x1)) * np.float32(.5))
        my = float((np.float32(y0) + np.float32(y1)) * np.float32(.5))
        indices = self.order[begin:end]
        points = self.locations[indices]
        quadrants = (points[:, 0] >= mx).astype(np.uint8) | ((points[:, 1] >= my).astype(np.uint8) << 1)
        partitions = [indices[quadrants == i] for i in range(4)]
        self.order[begin:end] = np.concatenate(partitions)
        children, offset = [], begin
        for quadrant, part in enumerate(partitions):
            if len(part):
                child_bounds = (mx if quadrant & 1 else x0, my if quadrant & 2 else y0,
                                x1 if quadrant & 1 else mx, y1 if quadrant & 2 else my)
                children.append(self._build(offset, offset + len(part), child_bounds, depth + 1))
                offset += len(part)
        node.children = tuple(children)
        return node_id

    def query(self, rect):
        if self.root is None:
            return np.empty(0, dtype=np.int32)
        # Match the float32 inclusive predicate used by the native tree and HBR.
        x0, y0, x1, y1 = np.asarray(rect, dtype=np.float32).tolist()
        covered, boundary, stack = [], [], [self.root]
        while stack:
            node = self.nodes[stack.pop()]
            nx0, ny0, nx1, ny1 = node.bounds
            if x1 < nx0 or x0 > nx1 or y1 < ny0 or y0 > ny1:
                continue
            if x0 <= nx0 and x1 >= nx1 and y0 <= ny0 and y1 >= ny1:
                covered.append(self.order[node.begin:node.end])
            elif not node.children:
                boundary.append(self.order[node.begin:node.end])
            else:
                stack.extend(node.children)
        # Filter boundary leaves together, as HBR batches its bucket candidates.
        if boundary:
            indices = np.concatenate(boundary)
            points = self.locations[indices]
            mask = ((points[:, 0] >= x0) & (points[:, 0] <= x1)
                    & (points[:, 1] >= y0) & (points[:, 1] <= y1))
            covered.append(indices[mask])
        return np.sort(np.concatenate(covered)) if covered else np.empty(0, dtype=np.int32)
