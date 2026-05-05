# Dataset Placement

This artifact is code-only. Place the prepared LESA JSONL datasets here before
running the experiments:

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

Each line is a JSON object with at least:

```text
id, type, coordinates or coords, centroid, bbox
```

`type` should be `polygon` or `polyline`. Coordinates are expected to use the
same normalized/preprocessed format as in the paper experiments.
