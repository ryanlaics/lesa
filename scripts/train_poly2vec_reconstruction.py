#!/usr/bin/env python3
import argparse
import gc
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from utils.poly2vec_baseline import (
    build_poly2vec_encoder,
    map_geom_type,
    normalize_shape_coords,
    poly2vec_is_available,
    resample_shape_coords,
)


class Poly2VecReconDataset(Dataset):
    def __init__(self, data_dir: str, split: str, max_samples: int = 0):
        items = []
        data_path = Path(data_dir) / f"{split}.jsonl"
        if not data_path.exists():
            raise FileNotFoundError(f"data split not found: {data_path}")
        with data_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                geom_type = str(item.get("type", "polygon"))
                if geom_type == "point":
                    continue
                coords = np.asarray(item.get("coords", []), dtype=np.float32)
                if coords.ndim != 2 or coords.shape[0] < 2 or coords.shape[1] != 2:
                    continue
                items.append(
                    {
                        "id": str(item.get("id", f"{geom_type}_{len(items)}")),
                        "type": geom_type,
                        "coords": coords.astype(np.float32),
                    }
                )
                if max_samples > 0 and len(items) >= max_samples:
                    break
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        return self.items[index]


def collate_poly2vec_recon(batch, seq_len: int):
    coords_list = []
    geom_types = []
    targets = []
    ids = []
    for item in batch:
        geom_type = str(item["type"])
        coords = normalize_shape_coords(np.asarray(item["coords"], dtype=np.float32))
        close_ring = map_geom_type(geom_type) == "polygons"
        target = resample_shape_coords(coords, seq_len=seq_len, close_ring=close_ring)
        coords_list.append(coords)
        geom_types.append(geom_type)
        targets.append(target)
        ids.append(str(item["id"]))
    return {
        "coords_list": coords_list,
        "geom_types": geom_types,
        "target": torch.from_numpy(np.stack(targets, axis=0).astype(np.float32)),
        "ids": ids,
    }


class Poly2VecReconModel(nn.Module):
    def __init__(self, encoder: nn.Module, embed_dim: int, seq_len: int, hidden_dim: int = 256):
        super().__init__()
        self.encoder = encoder
        self.seq_len = int(seq_len)
        self.decoder = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.seq_len * 2),
        )

    def forward(self, coords_list, geom_types, device: torch.device, max_len: int):
        from utils.poly2vec_baseline import encode_mixed_poly2vec

        z = encode_mixed_poly2vec(
            self.encoder,
            coords_list,
            geom_types,
            device=device,
            max_len=max_len,
        )
        z = F.normalize(z, dim=1, eps=1e-8)
        pred = self.decoder(z).view(-1, self.seq_len, 2)
        return pred, z


def run_epoch(model, loader, optimizer, device: torch.device, poly2vec_max_len: int, training: bool):
    model.train(training)
    total_loss = 0.0
    total_count = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in tqdm(loader, desc="train" if training else "val", leave=False):
            target = batch["target"].to(device)
            if training:
                optimizer.zero_grad()
            pred, _ = model(
                batch["coords_list"],
                batch["geom_types"],
                device=device,
                max_len=poly2vec_max_len,
            )
            loss = F.mse_loss(pred, target)
            if training:
                loss.backward()
                optimizer.step()

            bs = target.shape[0]
            total_loss += float(loss.item()) * bs
            total_count += bs

    return total_loss / max(total_count, 1)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a simple Poly2Vec-Recon baseline for unsupervised shape retrieval.")
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "data" / "newyork"))
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "outputs" / "shape_baselines_v2" / "poly2vec"))
    parser.add_argument("--train-split", type=str, default="train")
    parser.add_argument("--val-split", type=str, default="val")
    parser.add_argument("--max-train-samples", type=int, default=50000)
    parser.add_argument("--max-val-samples", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--poly2vec-max-len", type=int, default=128)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--poly2vec-hidden-dim", type=int, default=128)
    parser.add_argument("--decoder-hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--n-freqs", type=int, default=16)
    parser.add_argument("--w-min", type=float, default=0.5)
    parser.add_argument("--w-max", type=float, default=20.0)
    parser.add_argument(
        "--hard-exit-on-complete",
        action="store_true",
        help=(
            "Force an immediate process exit after writing outputs. "
            "Useful on some Linux/CUDA setups where Poly2Vec dependencies "
            "crash during Python interpreter shutdown."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    available, err = poly2vec_is_available()
    if not available:
        raise RuntimeError(
            "poly2vec-main unavailable. Please install its runtime dependencies first "
            f"(current error: {err})"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = Poly2VecReconDataset(args.data_dir, split=args.train_split, max_samples=args.max_train_samples)
    val_ds = Poly2VecReconDataset(args.data_dir, split=args.val_split, max_samples=args.max_val_samples)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"empty dataset: train={len(train_ds)}, val={len(val_ds)} from {args.data_dir}")

    collate_fn = lambda batch: collate_poly2vec_recon(batch, seq_len=args.seq_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    encoder, _ = build_poly2vec_encoder(
        device=device,
        d_out=args.embed_dim,
        d_hid=args.poly2vec_hidden_dim,
        dropout=args.dropout,
        n_freqs=args.n_freqs,
        w_min=args.w_min,
        w_max=args.w_max,
    )
    model = Poly2VecReconModel(
        encoder=encoder,
        embed_dim=args.embed_dim,
        seq_len=args.seq_len,
        hidden_dim=args.decoder_hidden_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, device, args.poly2vec_max_len, training=True)
        val_loss = run_epoch(model, val_loader, optimizer, device, args.poly2vec_max_len, training=False)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val - 1e-8:
            best_val = val_loss
            best_epoch = epoch
            torch.save(model.encoder.state_dict(), out_dir / "model.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "encoder_state_dict": model.encoder.state_dict(),
                    "decoder_state_dict": model.decoder.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val,
                    "args": vars(args),
                },
                out_dir / "recon_best.pt",
            )

    torch.save(
        {
            "encoder_state_dict": model.encoder.state_dict(),
            "decoder_state_dict": model.decoder.state_dict(),
            "args": vars(args),
        },
        out_dir / "recon_final.pt",
    )

    metrics = {
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "best_epoch": best_epoch,
        "best_val_recon_loss": best_val,
        "final_train_recon_loss": history["train_loss"][-1],
        "final_val_recon_loss": history["val_loss"][-1],
    }
    config = {
        **vars(args),
        "notes": [
            "This is a supplementary Poly2Vec-Recon baseline, not the original supervised Poly2Vec task.",
            "No PCA canonicalization is applied.",
            "No geometric denoising augmentation is applied.",
            "Use this baseline to measure how far Poly2Vec can go under a simple unsupervised reconstruction objective.",
        ],
    }

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "model_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "status.json").write_text(json.dumps({"completed": True}, indent=2), encoding="utf-8")

    del optimizer, model, train_loader, val_loader, train_ds, val_ds
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    if args.hard_exit_on_complete:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
