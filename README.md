# LESA VLDB Artifact Codebase

This is the code-only artifact for **LESA: A Learning-based Adaptive Framework
for Shape-aware Geospatial Queries**. It contains the main experiment drivers
for the paper's RQ1/RQ2/RQ3 results.

## 1. Contents

```text
codebase/
  geoshape_core.py              # LESA query engine and baselines
  exp_rq1_end_to_end.py         # RQ1 end-to-end query execution
  model/                        # CGE, HBR, and location-index baselines
  utils/                        # data loading, Hilbert/HBR, and workload helpers
  scripts/                      # numerical experiment scripts
  poly2vec-main/                # third-party Poly2Vec baseline source
  data/                         # dataset placeholder
```

## 2. Environment

Use Python 3.10 or newer.

```bash
cd codebase
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

For paper-aligned CPU timing:

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
```

RQ1/RQ3 evaluation runs on CPU. A CUDA GPU is useful only if reviewers choose
to retrain CGE checkpoints.

## 3. Data and Checkpoints

Prepared OSM-NY and OSM-SG JSONL datasets are available at:

https://drive.google.com/file/d/1SQLzVAU9TaBpktyJx6fTxLn_d9Dfu9gc/view?usp=sharing

Extract the archive so the layout is:

```text
data/
  newyork_nonpoint/{train,val,test}.jsonl
  singapore_nonpoint/{train,val,test}.jsonl
```

Place pretrained CGE checkpoints under:

```text
outputs/checkpoints/osm_ny/dae/shape_autoencoder_best.pth
outputs/checkpoints/osm_sg/dae/shape_autoencoder_best.pth
```

If checkpoints are unavailable, train them with the RQ2 commands below.

## 4. Quick Check

```bash
python -m py_compile geoshape_core.py exp_rq1_end_to_end.py
python - <<'PY'
import geoshape_core
import model.shape_autoencoder
import model.binary_hbr
import utils.experiment_data
import utils.rq3_benchmark
print("LESA artifact imports succeeded.")
PY
```

## 5. Main Experiments

### 5.1 RQ1: End-to-End Query Execution

```bash
python exp_rq1_end_to_end.py \
  --datasets OSM-NY \
  --full-data-dir data/newyork_nonpoint \
  --shape-data-dir data/newyork_nonpoint \
  --weights-path outputs/checkpoints/osm_ny/dae/shape_autoencoder_best.pth \
  --output-dir outputs/rq1_main/osm_ny

python exp_rq1_end_to_end.py \
  --datasets OSM-SG \
  --full-data-dir data/singapore_nonpoint \
  --shape-data-dir data/singapore_nonpoint \
  --weights-path outputs/checkpoints/osm_sg/dae/shape_autoencoder_best.pth \
  --adaptive-hbr-bucket-ceiling 5 \
  --output-dir outputs/rq1_main/osm_sg
```

Main outputs:

```text
rq1_end_to_end_static_summary.csv
rq1_answer_quality_summary.csv
rq1_bucket_summary.csv
```

### 5.2 RQ2: Shape Index Validation

Train CGE checkpoints if needed:

```bash
python scripts/train_shape_autoencoder.py \
  --data_dir data/newyork_nonpoint \
  --output_dir outputs/checkpoints/osm_ny/dae

python scripts/train_shape_autoencoder.py \
  --data_dir data/singapore_nonpoint \
  --output_dir outputs/checkpoints/osm_sg/dae
```

Run the numerical RQ2 evaluations:

```bash
python scripts/eval_geometry_corruption_pretrained.py \
  --weights-root outputs/checkpoints \
  --out-dir outputs/rq2_corruption

python scripts/eval_rq2_query_latency.py \
  --weights-root outputs/checkpoints \
  --out-dir outputs/rq2_latency

python scripts/eval_rq2_proxy_fidelity.py \
  --output-dir outputs/rq2_fidelity
```

### 5.3 RQ3: Location Index Validation

```bash
python scripts/eval_rq3_location_indexing.py \
  --data-root data \
  --output-dir outputs/rq3_location_indexing

python scripts/eval_rq3_counting.py \
  --radii 0.01 0.02 \
  --output-dir outputs/rq3_counting
```

## 6. Notes

- The artifact is code-only; datasets, checkpoints, and generated outputs are
  intentionally not included.
- `Oracle` is a non-deployable latency reference, not a learned strategy.
- Small timing differences across machines and repeated runs are expected.
- `poly2vec-main/` is included as third-party baseline source and is not
  invoked directly by the commands above.
