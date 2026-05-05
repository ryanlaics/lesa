from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .shape_autoencoder import LightShapeAutoencoder64


_MODEL_CHANNELS = {
    "ultra_light": 16,
    "lightweight": 24,
    "standard": 32,
}


class ShapeAutoencoder(nn.Module):
    """
    Compatibility wrapper for the legacy shape embedding API.

    The repository's maintained backbone is still the 64x64 autoencoder. This
    wrapper keeps the old ``img_size`` and ``model_type`` interface alive by
    resizing inputs to 64x64 for encoding and resizing reconstructions back to
    the requested image size.
    """

    def __init__(
        self,
        img_size: int = 256,
        model_type: str = "lightweight",
        latent_dim: int = 64,
        dropout_rate: float = 0.1,
    ) -> None:
        super().__init__()
        if model_type not in _MODEL_CHANNELS:
            raise ValueError(f"Unsupported model_type: {model_type}")

        self.img_size = int(img_size)
        self.model_type = model_type
        self.latent_dim = int(latent_dim)
        self.backbone = LightShapeAutoencoder64(
            latent_dim=self.latent_dim,
            base_channels=_MODEL_CHANNELS[model_type],
            dropout_rate=dropout_rate,
        )

    def _resize_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] == (64, 64):
            return x
        return F.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False)

    def _resize_output(self, x: torch.Tensor, target_size: Tuple[int, int] | None = None) -> torch.Tensor:
        size = target_size or (self.img_size, self.img_size)
        if x.shape[-2:] == size:
            return x
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.encode(self._resize_input(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self._resize_output(self.backbone.decode(z))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        recon = self._resize_output(self.backbone.decode(z), target_size=tuple(x.shape[-2:]))
        return recon, z

    def load_state_dict(self, state_dict: Dict[str, torch.Tensor], strict: bool = True):  # type: ignore[override]
        if state_dict and not any(key.startswith("backbone.") for key in state_dict):
            state_dict = {f"backbone.{key}": value for key, value in state_dict.items()}
        return super().load_state_dict(state_dict, strict=strict)


def create_shape_autoencoder(
    model_type: str = "lightweight",
    img_size: int = 256,
    latent_dim: int = 64,
    dropout_rate: float = 0.1,
) -> tuple[ShapeAutoencoder, Dict[str, int | str]]:
    model = ShapeAutoencoder(
        img_size=img_size,
        model_type=model_type,
        latent_dim=latent_dim,
        dropout_rate=dropout_rate,
    )
    config: Dict[str, int | str] = {
        "model_type": model_type,
        "img_size": int(img_size),
        "latent_dim": int(latent_dim),
        "base_channels": _MODEL_CHANNELS[model_type],
    }
    return model, config
