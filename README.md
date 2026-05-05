# LESA VLDB Artifact Codebase

This is a compact code-only artifact for the main experiments of **LESA:
Learning-based Shape-Aware Geospatial Query Processing**. It contains the code
needed to reproduce the main RQ1/RQ2/RQ3 results in the paper, but does not
bundle real datasets, trained checkpoints, or generated result files.

## 1. Contents

```text
codebase/
  geoshape_core.py              # LESA system implementation
  exp_rq3_end_to_end.py         # RQ1 end-to-end query execution
  model/                        # CGE, HBR, and baseline model definitions
  utils/                        # data loading, Hilbert/HBR, workload helpers
  scripts/                      # main experiment and plotting scripts
  poly2vec-main/                # Poly2Vec baseline source
  data/                         # empty dataset placeholders
```

Only main paper experiments are included. Auxiliary ablations, scalability
stress tests, storage breakdowns, and old exploratory scripts are intentionally
omitted.

## 2. Environment

Use Python 3.10 or newer.

```bash
cd codebase
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

For paper-aligned CPU timing, use one thread:

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
```

## 3. Data Layout

Place the prepared JSONL datasets under:

```text
data/
  newyork_nonpoint/
    train.jsonl
    val.jsonl
    test.jsonl
  singapore_nonpoint/
    train.jsonl
    val.jsonl
    test.jsonl
```

Each record should contain object id, geometry type (`polygon` or `polyline`),
coordinates, centroid, and bounding box. See `data/README.md` for the expected
layout.

If using pretrained encoders instead of retraining, place checkpoints under:

```text
outputs/rq1_final_nonpoint/osm_ny/dae/shape_autoencoder_best.pth
outputs/rq1_final_nonpoint/osm_sg/dae/shape_autoencoder_best.pth
outputs/rq1_final_nonpoint/osm_ny/{cl,gru,lstm,poly2vec}/...
outputs/rq1_final_nonpoint/osm_sg/{cl,gru,lstm,poly2vec}/...
```

## 4. Quick Check

```bash
python -m py_compile geoshape_core.py exp_rq3_end_to_end.py
python - <<'PY'
import geoshape_core
import model.shape_autoencoder
import model.binary_hbr
import utils.experiment_data
import utils.rq2_benchmark
print("LESA artifact imports succeeded.")
PY
```

## 5. Main Experiments

Most experiment scripts use the paper configuration as their default. The
commands below therefore only pass dataset/checkpoint locations, output
locations, and dataset-specific switches.

### RQ1: End-to-End Query Execution

Run OSM-NY:

```bash
python exp_rq3_end_to_end.py \
  --datasets OSM-NY \
  --full-data-dir data/newyork_nonpoint \
  --shape-data-dir data/newyork_nonpoint \
  --weights-path outputs/rq1_final_nonpoint/osm_ny/dae/shape_autoencoder_best.pth \
  --output-dir outputs/rq1_main/osm_ny
```

Run OSM-SG:

```bash
python exp_rq3_end_to_end.py \
  --datasets OSM-SG \
  --full-data-dir data/singapore_nonpoint \
  --shape-data-dir data/singapore_nonpoint \
  --weights-path outputs/rq1_final_nonpoint/osm_sg/dae/shape_autoencoder_best.pth \
  --adaptive-hbr-bucket-ceiling 5 \
  --output-dir outputs/rq1_main/osm_sg
```

Outputs include:

```text
rq3_end_to_end_static_summary.csv
rq3_answer_quality_summary.csv
rq3_bucket_summary.csv
```

To plot the regime-crossover figure, combine the NY/SG bucket summaries and run:

```bash
python scripts/plot_rq3_regime.py \
  --input-csv outputs/rq1_main/combined_bucket_summary.csv \
  --output outputs/figures/rq3_regime_curves.pdf
```

### RQ2: Shape Index Validation

Train CGE if checkpoints are unavailable:

```bash
python scripts/train_shape_autoencoder.py
```

Use the same command with `data/singapore_nonpoint` and
`outputs/rq1_final_nonpoint/osm_sg/dae` for OSM-SG:

```bash
python scripts/train_shape_autoencoder.py \
  --data_dir data/singapore_nonpoint \
  --output_dir outputs/rq1_final_nonpoint/osm_sg/dae
```

Run robustness and latency evaluations:

```bash
python scripts/eval_geometry_corruption_pretrained.py \
  --weights-root outputs/rq1_final_nonpoint \
  --out-dir outputs/rq2_corruption

python scripts/eval_rq1_query_latency.py \
  --weights-root outputs/rq1_final_nonpoint \
  --out-dir outputs/rq2_latency
```

Fresh rotation sweeps use `scripts/exp_rotation_invariance.py` with explicit
model checkpoint paths. The paper-style combined robustness plot can be
regenerated directly from the embedded paper data below.

Run fidelity and qualitative retrieval:

```bash
python scripts/eval_rq1_proxy_fidelity.py \
  --output-dir outputs/rq2_fidelity

python scripts/plot_cge_top4_retrieval.py \
  --output outputs/figures/fig_shapesample_sg.pdf
```

The paper-style robustness figure can be regenerated with:

```bash
python scripts/plot_rq1_joint_curves.py
```

### RQ3: Location Index Validation

Run the main learned location-index benchmark:

```bash
python scripts/eval_rq2_location_indexing.py \
  --data-root data \
  --output-dir outputs/rq3_location_indexing
```

Run HBR counting and bounded scans:

```bash
python scripts/eval_rq2_counting.py \
  --radii 0.01 0.02 \
  --output-dir outputs/rq3_counting
```

## 6. Notes

- Random seeds are fixed in the commands above.
- Small latency differences across machines are expected.
- `Oracle` is a non-deployable latency reference, not a learned strategy.
- `poly2vec-main/` is included only as source code for the Poly2Vec baseline.
