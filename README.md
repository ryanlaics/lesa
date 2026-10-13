# LESA: A Learning-based Adaptive Framework for Shape-aware Geospatial Queries

LESA retrieves the objects inside a query window whose shapes most resemble a
target geometry. Location determines eligibility; shape similarity determines
ranking. This package contains the WSD-based implementation and baseline sources.

## Method overview

- **Location index:** object records are stored in Hilbert order. The Window Scan
  Directory (WSD) supplies merged scan ranges, their scan volume, and an estimated
  spatial-match count.
- **Shape index:** the Canonical Geometry Encoder (CGE) maps geometry to shape
  vectors. HNSW indexes distinct vectors; each dictionary entry has a posting list
  of object positions in the same storage order.
- **Adaptive Query Optimizer (AQO):** calibrated costs choose the starting plan.
  Shape-First probes dictionary entries and intersects their posting lists with
  scan ranges. AQO increases the round cost budget and falls back when it exceeds
  the Location-First estimate.

Location-First scores vectors in the merged scan ranges, applies the window test,
and selects the final top-k. Shape-First reuses each retrieved entry's score for
its objects. The query adapter returns original zero-based object row numbers.

## Code structure

| File or directory | Purpose |
| --- | --- |
| `lesa.py` | Prepared-array input, index construction, query CLI |
| `runtime.py` | WSD analysis, shape dictionary, posting lists, calibrated AQO |
| `hilbert_encoder.py` | Coordinate-to-Hilbert-key mapping |
| `merged_scan.py` | Location-First and VectorScan operators |
| `partial_topk.py` | Partial selection and stable score-tie handling |
| `cge.py` | Geometry preprocessing, CGE model, perturbations and loss |
| `encode.py` | Geometry encoding using a trained checkpoint |
| `baselines/` | Tree-Refine, Fused-Joint, Shape-Widen and ACORN sources |
| `smoke_test.py` | Small synthetic checks for LESA |
| `smoke_test_baselines.py` | Tree correctness and baseline-interface checks |
| `PROVENANCE.json`, `BASELINE_PROVENANCE.json` | Source locations and extraction hashes |
| `MANIFEST.json` | Checksums of packaged files |

## Installation and quick checks

Python 3.10 or newer. Run commands from the package root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-baselines.txt

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python smoke_test.py
python smoke_test_baselines.py
```

For LESA alone, install `requirements.txt`. For geometry encoding, additionally
install `requirements-cge.txt`. Building hnswlib from source requires a C++
compiler. ACORN has separate native build requirements described below.

The checks use 128 synthetic objects. They cover scans, posting lists, boundary
and empty windows, score ties, progressive execution and tree-refinement results.
The Fused-Joint check exercises its interface; the Shape-Widen check exercises
its widening loop with a test fixture. These checks produce no paper benchmarks.
The tested dependency versions and check coverage are in
[`tested_environment.json`](tested_environment.json).

## Geometry encoding

`encode.py` accepts a **JSON array**, with one record per geometry:

```json
[
  {"type": "polygon", "coords": [[0,0], [2,0], [2,1], [0,1], [0,0]]},
  {"type": "polyline", "coords": [[0,0], [1,1], [2,1]]}
]
```

Polygons undergo principal-axis alignment; polylines retain orientation. The
encoder canonicalizes and rasterizes each geometry, then emits a unit-normalized
float32 shape vector.

```bash
python encode.py \
  --geometries shapes.json \
  --checkpoint trained.pt \
  --output vectors.npy
```

The checkpoint must match the selected architecture (`--latent-dim 64` and
`--base-channels 32` by default). The package includes the model, perturbation
routines and reconstruction loss. Training orchestration and trained checkpoints
are supplied separately.

## Prepared data and calibration

The query runner consumes two NPZ files:

| File | Array | Shape and meaning |
| --- | --- | --- |
| `data.npz` | `coordinates` | `(N, 2)` float32 anchors, normalized per axis to `[0,1]` |
| `data.npz` | `vectors` | `(N, d)` float32 unit shape vectors |
| `queries.npz` | `queries` | `(Q, d)` target shape vectors |
| `queries.npz` | `windows` | `(Q, 4)`: xmin, ymin, xmax, ymax |

Rows of the two corpus arrays must refer to the same objects in original order.
Windows use the same normalized coordinate system as anchors. Boundary anchors
are included; the adapter clips windows to the indexed domain.

Supply saved calibration for the dataset, k and machine being queried:

- `location_cost.json`: `{"coefficients": [a0, a_scan, a_match]}`, with costs in
  milliseconds. Scan volume models reading and scoring work; estimated spatial
  matches model subsequent processing.
- `probe_cost.csv`: columns `N,k_prime,T_shape_ms,best_operator,sequential_ms`.
  Budgets are ascending and end at the distinct-vector count; round costs are
  positive and nondecreasing. `best_operator` is `hnsw` or `sequential`, matching
  the original calibration format.

The smoke test creates synthetic calibration only for correctness checks. Real
query runs require measured calibration; this package reads those measurements.

## Query execution

```bash
python lesa.py \
  --data data.npz \
  --queries queries.npz \
  --model location_cost.json \
  --curve probe_cost.csv \
  --k 10 \
  --cache artifacts \
  --output results.json
```

The output contains result IDs and per-query timing/routing statistics. Query
execution starts with an encoded target; corpus loading, index construction and
geometry encoding precede that timer. Statistics report planning separately.
Index caches are keyed by the input arrays.

The adapter uses WSD s=10, beta=1, ef_min=10, HNSW M=32 and ef_construction=200,
with direct singleton handling and fast planning disabled. The extracted engine
retains its exact VectorScan branch and recorded calibration interface.

## Baselines

| Method | Included implementation |
| --- | --- |
| RTree-Refine | `baselines/tree_refine.py`: array IDs via `intersection_v` |
| KDTree-Refine | Same module: cKDTree window candidates and exact window test |
| Quadtree-Refine | Same module and `baselines/point_quadtree.py` |
| VectorScan | `merged_scan.py` |
| Fixed LESA plans | Operators in `merged_scan.py` and `runtime.py` |
| Fused-Joint | `baselines/fused_joint.py` |
| Shape-Widen | `baselines/shape_widen.py`: mixin using a supplied shape-probe operator |
| PostFilter-Iter | `runtime.Engine`, object-level index, `Prog-nofallback`; registration in `baselines/postfilter_protocol.txt` |
| ACORN | `baselines/acorn/`: repaired native implementation, bridge and Python adapter |

Tree-Refine keeps the original record order and uses array gathering, vectorized
scoring and partial top-k. The extracted tree experiment operator uses k=10.
Baseline interfaces and required host objects are documented in
[`baselines/README.md`](baselines/README.md).

ACORN requires its Faiss fork, OpenMP and BLAS. Its directory includes the
one-element allocation fix, a C++ bridge, and library-loading instructions in
[`baselines/acorn/README.md`](baselines/acorn/README.md). Native compilation and
ACORN experiments were not rerun while packaging.

## Reproducing measurements

This package provides the core query runner, encoder inference and baseline
operators. Reproducing the paper's five-round measurements additionally requires
the original datasets, query workloads, checkpoints, validation settings, saved
indexes and calibration. Those artifacts and the campaign scheduler are separate.

Algorithm bodies are extracted from the experiment sources. Packaging adds
portable input/import wrappers and configurable ACORN library paths; provenance
files record their origin. Raw data, outputs, caches and compiled libraries are
excluded from this source package.
