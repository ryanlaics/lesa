from __future__ import annotations

import logging

from utils.experiment_data import load_named_joint_query_dataset


logger = logging.getLogger(__name__)


def load_singapore_data_stream(limit=None, device="cpu", weights_path=None):
    data = load_named_joint_query_dataset(
        "OSM-SG",
        limit=limit,
        device=device,
        weights_path=weights_path,
    )
    return data["shape_ids"], data["shape_locs"], data["poly_bounds"], data["shapes"]


def load_singapore_data(limit=None, device="cpu", weights_path=None):
    return load_singapore_data_stream(limit=limit, device=device, weights_path=weights_path)
