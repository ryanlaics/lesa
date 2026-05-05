import numpy as np
import pickle

class _Node:
    def __init__(self, bbox, is_leaf):
        self.bbox = bbox
        self.is_leaf = is_leaf
        self.children = []
        self.entries = []

def _union(a, b):
    return np.array([
        min(a[0], b[0]),
        min(a[1], b[1]),
        max(a[2], b[2]),
        max(a[3], b[3])
    ], dtype=np.float64)

def _intersects(a, b):
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])

class SimpleRTreeIndex:
    def __init__(self, max_children: int = 64):
        self.max_children = int(max_children)
        self.root = None
        self.ids = None
        self.bboxes = None

    def _build_leaves(self, bboxes):
        order = np.argsort(bboxes[:, 0])
        leaves = []
        M = self.max_children
        for i in range(0, len(order), M):
            idxs = order[i:i+M]
            node_bbox = bboxes[idxs[0]].copy()
            n = _Node(node_bbox, True)
            for j in idxs:
                bb = bboxes[j]
                n.entries.append((bb, int(j)))
                node_bbox = _union(node_bbox, bb)
            n.bbox = node_bbox
            leaves.append(n)
        return leaves

    def _build_upper(self, nodes):
        M = self.max_children
        cur = nodes
        while len(cur) > M:
            nxt = []
            for i in range(0, len(cur), M):
                group = cur[i:i+M]
                node_bbox = group[0].bbox.copy()
                n = _Node(node_bbox, False)
                for g in group:
                    n.children.append(g)
                    node_bbox = _union(node_bbox, g.bbox)
                n.bbox = node_bbox
                nxt.append(n)
            cur = nxt
        root_bbox = cur[0].bbox.copy()
        root = _Node(root_bbox, False)
        for g in cur:
            root.children.append(g)
            root_bbox = _union(root_bbox, g.bbox)
        root.bbox = root_bbox
        return root

    def build(self, ids, bboxes):
        self.ids = list(ids)
        self.bboxes = np.asarray(bboxes, dtype=np.float64)
        leaves = self._build_leaves(self.bboxes)
        self.root = self._build_upper(leaves) if len(leaves) > 1 else leaves[0]

    def _query_node(self, node, rect, out):
        if not _intersects(node.bbox, rect):
            return
        if node.is_leaf:
            for bb, idx in node.entries:
                if _intersects(bb, rect):
                    out.append(idx)
        else:
            for ch in node.children:
                self._query_node(ch, rect, out)

    def query_rect(self, rect):
        r = np.asarray(rect, dtype=np.float64)
        out = []
        if self.root is not None:
            self._query_node(self.root, r, out)
        return out

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump({
                'max_children': self.max_children,
                'ids': self.ids,
                'bboxes': self.bboxes,
                'root': self.root
            }, f)

    def load(self, path):
        with open(path, 'rb') as f:
            obj = pickle.load(f)
        self.max_children = int(obj['max_children'])
        self.ids = list(obj['ids'])
        self.bboxes = np.asarray(obj['bboxes'], dtype=np.float64)
        self.root = obj['root']
