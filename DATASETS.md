# Dataset sources

Download the source datasets below and convert them to LESA JSONL with the included preparation scripts.

| Paper dataset | Public source | Paper corpus |
|---|---|---|
| OSM-NY | [OpenStreetMap New York extract](https://download.geofabrik.de/north-america/us/new-york.html); select the city region | 1,292,226 geometries |
| OSM-SG | [OpenStreetMap Malaysia/Singapore/Brunei extract](https://download.geofabrik.de/asia/malaysia-singapore-brunei.html); select Singapore | 155,885 geometries |
| MS-Bldg. | [Microsoft US Building Footprints](https://github.com/microsoft/USBuildingFootprints), Alabama | 200,000 polygons |
| HydroLAKES | [HydroLAKES official data downloads](https://www.hydrosheds.org/products/hydrolakes), lake polygons | 1,000,000 polygons |

The table reports the corpus sizes evaluated in the paper. Preparation operates on the downloaded source release, with selection settings and output counts recorded in a manifest. Train CGE on the resulting JSONL files using `scripts/train_cge.py`.

For inputs, retain stable object IDs, polygon exterior rings and ordered polyline vertices. The OSM adapter uses mean-vertex spatial anchors, matching the original JSONL exporter. The Microsoft and HydroLAKES converters use polygon area centroids. Keep one coordinate system per corpus; use a projected system for Singapore. Use disjoint training/validation/test object sets. Select the indexed object set through the query CLI's `--corpus` argument.

## Preparation scripts

Install the optional data-processing dependencies:

```bash
pip install -r requirements-data.txt
```

### OpenStreetMap

Download a `.osm.pbf` extract from the linked Geofabrik page, then run:

```bash
python scripts/prepare_osm.py \
  --input data_raw/new-york-latest.osm.pbf --dataset OSM-NY \
  --bbox -74.26 40.49 -73.70 40.92 \
  --output-dir data/newyork_nonpoint

python scripts/prepare_osm.py \
  --input data_raw/malaysia-singapore-brunei-latest.osm.pbf --dataset OSM-SG \
  --bbox 103.60 1.15 104.10 1.48 \
  --output-dir data/singapore_nonpoint
```

The commands use example regional bounding boxes; set `--bbox` to select the desired study region. The adapter extracts building/region areas and highway polylines, omits points, preserves exterior vertex order, and emits multipart polygons separately. Selection uses the mean-vertex anchor and retains complete geometries. Coordinates are projected to EPSG:3857 for New York and EPSG:3414 for Singapore.

### Microsoft building footprints

```bash
python scripts/prepare_ms_buildings.py \
  --states Alabama --max-records 200000 \
  --output-dir data/ms_buildings_200000
```

The converter downloads and processes the state data: it reads the GeoJSON archive, selects the largest component of multipart footprints, projects to EPSG:5070, and retains the first 200,000 convertible records. Coordinates are rounded to three decimal places.

### HydroLAKES

```bash
python scripts/prepare_hydrolakes.py \
  --max-records 1000000 --seed 42 \
  --output-dir data/hydrolakes_1000000
```

The converter downloads the polygon shapefile, selects the largest component of multipart lakes, projects to EPSG:6933, and selects up to one million records by stable ID hashing. Exterior rings are deterministically thinned to at most 256 vertices; coordinates are rounded to three decimal places.

Each script writes `train.jsonl`, `val.jsonl`, `test.jsonl`, and a manifest recording processing settings and object counts. The scripts use deterministic ID-based 70/15/15 splits with seed 42.

## Local layout

Store prepared OSM datasets as JSONL files using the following layout:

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

The training script takes explicit training and validation paths. The query script takes the indexed corpus through `--corpus`; this path determines the indexed object set independently of the training split. Checkpoints are written to the directory selected by `--output`.

Observe the upstream terms when obtaining or redistributing data. OpenStreetMap attribution and licensing are described at [OpenStreetMap copyright](https://www.openstreetmap.org/copyright); the Microsoft repository and HydroLAKES download page state their respective terms.
