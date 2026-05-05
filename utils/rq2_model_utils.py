from __future__ import annotations

import torch


def unwrap_model_state(state):
    if isinstance(state, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            nested = state.get(key)
            if isinstance(nested, dict):
                return nested
    return state


def infer_shape_latent_dim(path: str, device: torch.device, default: int = 64) -> int:
    state = unwrap_model_state(torch.load(path, map_location=device))
    if isinstance(state, dict):
        for key, value in state.items():
            if key.startswith("encoder") and key.endswith("weight") and getattr(value, "ndim", 0) == 2:
                return int(value.shape[0])
        for key in ("decoder.0.weight", "dec_fc.weight"):
            weight = state.get(key)
            if weight is not None and getattr(weight, "ndim", 0) == 2:
                return int(weight.shape[1])
        enc_fc = state.get("enc_fc.weight")
        if enc_fc is not None and getattr(enc_fc, "ndim", 0) == 2:
            # LightShapeVAE64 enc_fc emits concatenated mu/logvar, so its
            # output dimension is 2 * latent_dim.
            return int(enc_fc.shape[0] // 2)
    return int(default)


def infer_cl_proj_dim(path: str, device: torch.device, default: int = 64) -> int:
    state = unwrap_model_state(torch.load(path, map_location=device))
    if isinstance(state, dict):
        for key in ("projector.2.weight", "projector.0.weight"):
            weight = state.get(key)
            if weight is not None and getattr(weight, "ndim", 0) == 2:
                return int(weight.shape[0])
    return int(default)


def infer_seq_model_config(
    path: str,
    device: torch.device,
    default_hidden: int = 128,
    default_latent: int = 64,
    default_num_layers: int = 1,
):
    state = unwrap_model_state(torch.load(path, map_location=device))
    hidden_dim = int(default_hidden)
    latent_dim = int(default_latent)
    num_layers = int(default_num_layers)
    if isinstance(state, dict):
        to_latent = state.get("to_latent.weight")
        if to_latent is not None and getattr(to_latent, "ndim", 0) == 2:
            latent_dim = int(to_latent.shape[0])
            hidden_dim = int(to_latent.shape[1])
        layer_keys = [k for k in state.keys() if k.startswith("enc.weight_ih_l")]
        if layer_keys:
            num_layers = len(layer_keys)
    return hidden_dim, latent_dim, num_layers
