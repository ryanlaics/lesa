from __future__ import annotations

from utils.experiment_data import load_named_joint_query_dataset


def load_newyork_data_stream(limit=None, device="cpu", weights_path=None):
    data = load_named_joint_query_dataset(
        "OSM-NY",
        limit=limit,
        device=device,
        weights_path=weights_path,
    )
    return data["shape_ids"], data["shape_locs"], data["poly_bounds"], data["shapes"]


def load_newyork_data(limit=None, device="cpu", weights_path=None):
    return load_newyork_data_stream(limit=limit, device=device, weights_path=weights_path)
