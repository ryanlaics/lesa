# LESA — SIGMOD 2027 Review Artifact

This artifact accompanies **LESA: A Learning-based Adaptive Framework for Shape-aware Geospatial Queries**, submitted to the SIGMOD 2027 Research Track. It implements CGE for shape encoding, HBR for spatial access, and AQO for cost-based selection between Location-First and Shape-First execution.

## Code structure

- `model/shape_autoencoder.py`: CGE encoder, decoder, and reconstruction loss.
- `utils/data_processing.py`, `utils/cge_views.py`: canonicalization, rasterization, and geometry-space denoising.
- `model/binary_hbr.py`, `utils/hilbert_encoder.py`: Hilbert-prefix routing, linear experts, and learned splitting.
- `geoshape_core.py`: spatial statistics, shape density, probe budgeting, calibrated cost models, and the two query execution orders.
- `cpp/hbr_lookup.hpp`, `utils/export_hbr.py`: bounded exact key correction and tree export.
- `scripts/`: dataset preparation, CGE training, query execution, and a synthetic smoke check.

## Installation and smoke test

Python 3.10 or newer; C++17 only for the optional exact-lookup header.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
python scripts/smoke.py
```

The smoke check creates a small synthetic corpus in memory, runs CGE forward/backward, checks exact spatial filtering, and executes Shape-First and AQO. CGE training supports CPU or CUDA; query execution uses CPU.

## Geometry input

Use one JSON object per line:

```json
{"id":"object-0","type":"polygon","coords":[[0,0],[2,0],[2,1],[0,1],[0,0]],"centroid":[1,0.5]}
```

`type` is `polygon` or `polyline`. `coords` is an ordered vertex array; polygon input uses the exterior ring. `centroid` is the spatial anchor. If omitted, the loader computes the area centroid or length-weighted centroid. All records must share a coordinate system. Use projected coordinates for OSM-SG, as in the paper. The query CLI normalizes centroid coordinates to `[0,1]^2` using corpus bounds and prints those bounds. Query windows use these normalized coordinates.

Public sources, preparation commands, and dataset layout are documented in [DATASETS.md](DATASETS.md). Raw-data preparation uses the optional dependencies in `requirements-data.txt`.

## CGE training

```bash
python scripts/train_cge.py \
  --train data/singapore_nonpoint/train.jsonl \
  --val data/singapore_nonpoint/val.jsonl \
  --output outputs/cge --epochs 100 --device cpu
```

The training entry point uses the core encoder and geometry-corruption routines, MSE reconstruction, Adam, and a cosine learning-rate schedule. Polygons use PCA alignment; polylines retain orientation. It saves a state dictionary at `outputs/cge/shape_autoencoder_best.pth`. Training and validation files must contain disjoint objects. Use `--epochs 50` for the MS-Bldg. configuration.

## Query execution

```bash
python scripts/query.py \
  --corpus data/singapore_nonpoint/train.jsonl \
  --weights outputs/cge/shape_autoencoder_best.pth \
  --dataset OSM-SG --target-index 0 \
  --window 0.2 0.2 0.4 0.4 --k 10
```

To encode an ad-hoc target, pass `--target data/target.jsonl`; its first record supplies the target geometry. The output reports the selected access order, query-execution latency, and object IDs. Execution timing starts from an available query embedding. Index construction, encoder inference, and cost calibration precede that timer.

`config.json` sets the main AQO parameters, including `eta=30` for OSM-SG and `eta=10` for the other datasets. The engine receives unit shape vectors, normalized locations, and shared object IDs. `static_location_first` and `static_shape_first` expose its two execution paths. The package provides the core method implementation with runnable data preparation, training, and query entry points.

HBR parameters control routing stride, reference-subtree population, and split-policy training. The query engine uses the RQ1 constructor settings. The RQ3 grid-selected HBR configuration uses reference population 320, root/descendant eligibility 32/64, and 12 split-training epochs, as recorded in the paper appendix.

## Exact Hilbert-key lookup

`cpp/hbr_lookup.hpp` implements lower-bound lookup over exported 32-bit Hilbert keys using stride 10. It supports duplicate and absent keys; two lower bounds give a half-open interval count. 

```python
from utils.export_hbr import export_hbr
export_hbr(engine.hbr, "outputs/router")
```

This writes `router.entries.bin` and `router.shifts.bin`. Load them into `lesa::Tree` and call `lesa::lookup<false>(tree, sorted_keys, key, counters)`.
