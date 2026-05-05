#!/usr/bin/env python3
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from utils.dataset import OSMDataset
from utils.data_processing import GeometryProcessor
from model.shape_point_autoencoder import SeqGRUPointAE, SeqLSTMPointAE


def maybe_close_ring(coords: np.ndarray, geom_type: str) -> np.ndarray:
    pts = np.asarray(coords, dtype=np.float32)
    if str(geom_type) == "polygon" and pts.shape[0] >= 2:
        if np.linalg.norm(pts[0] - pts[-1]) > 1e-6:
            pts = np.concatenate([pts, pts[:1]], axis=0)
    return pts.astype(np.float32)


def resample_polyline(coords: np.ndarray, L: int) -> tuple:
    coords = np.asarray(coords, dtype=np.float32)
    n = coords.shape[0]
    if n <= 1:
        return np.zeros((L, 2), dtype=np.float32), 0
    diffs = coords[1:] - coords[:-1]
    seg = np.linalg.norm(diffs, axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    total = float(s[-1])
    if total <= 1e-8:
        out = np.zeros((L, 2), dtype=np.float32)
        out[: min(n, L)] = coords[: min(n, L)]
        return out, min(n, L)
    t = np.linspace(0.0, total, num=L, dtype=np.float32)
    idx = np.searchsorted(s, t, side="right") - 1
    idx = np.clip(idx, 0, n - 2)
    t0 = s[idx]
    t1 = s[idx + 1]
    alpha = (t - t0) / np.maximum(t1 - t0, 1e-8)
    pts = coords[idx] + (coords[idx + 1] - coords[idx]) * alpha[:, None]
    return pts.astype(np.float32), L


def masked_mse(pred: torch.Tensor, target: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    L = target.shape[1]
    mask = (torch.arange(L, device=target.device)[None, :] < lengths[:, None]).unsqueeze(-1).float()
    return torch.mean(((pred - target) * mask) ** 2)


def collect_seq_arrays(ds: OSMDataset, max_samples: int, max_len: int, gp: GeometryProcessor) -> tuple:
    seqs = []
    lens = []
    c = 0
    for i in tqdm(range(len(ds)), desc="Collect sequences", leave=False):
        it = ds[i]
        item = it["item"]
        geom_type = str(item.get("type", "")).lower()
        if geom_type == "point":
            continue
        coords = np.asarray(item.get("coords", []), dtype=np.float32)
        if coords.size == 0 or coords.shape[0] <= 1:
            continue
        coords = maybe_close_ring(coords, geom_type)
        try:
            coords = gp.normalize_to_unit_range(coords)
        except Exception:
            pass
        q, L = resample_polyline(coords, max_len)
        seqs.append(q)
        lens.append(L)
        c += 1
        if c >= max_samples:
            break
    if not seqs:
        return np.zeros((0, max_len, 2), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    X = np.stack(seqs, axis=0).astype(np.float32)
    lengths = np.asarray(lens, dtype=np.int64)
    return X, lengths


def main():
    p = argparse.ArgumentParser(description="Train/Eval point-based shape autoencoders (GRU/LSTM)")
    p.add_argument("--data-dir", type=str, default=str(ROOT / "data"))
    p.add_argument("--output-dir", type=str, default=str(ROOT / "outputs/shape_point_autoencoder"))
    p.add_argument("--baseline", type=str, default="gru", choices=["gru", "lstm"])
    p.add_argument("--seq-max-len", type=int, default=128)
    p.add_argument("--max-samples", type=int, default=50000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=1)
    p.add_argument("--embed-batch-size", type=int, default=1024)
    p.add_argument("--dist-sigmas", type=float, nargs="+", default=[0.001, 0.005, 0.01])
    p.add_argument("--skip-downsample", action="store_true", default=True)
    p.add_argument("--include-downsample", action="store_false", dest="skip_downsample")
    p.add_argument("--fixed-sampling", action="store_true", default=True)
    p.add_argument("--no-fixed-sampling", action="store_false", dest="fixed_sampling")
    p.add_argument("--dist-seed", type=int, default=42)
    p.add_argument("--eval-queries", type=int, default=500)
    p.add_argument("--eval-gallery-max", type=int, default=5000)
    p.add_argument("--eval-seed", type=int, default=42)
    p.add_argument("--logit-temp", type=float, default=0.05)
    p.add_argument("--jaccard-k", type=int, default=10)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--weights", type=str, default=None)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    os.makedirs(args.output_dir, exist_ok=True)

    ds_train = OSMDataset(args.data_dir, split="train", dataset_type="shape", img_size=64)
    ds_val = OSMDataset(args.data_dir, split="val", dataset_type="shape", img_size=64)

    stats = {}
    stats_path = Path(args.data_dir) / "global_stats.json"
    if stats_path.exists():
        try:
            with stats_path.open("r", encoding="utf-8") as f:
                stats = json.load(f)
        except Exception:
            stats = {}
    gp = GeometryProcessor(img_size=64, global_stats=stats)

    Xtr, Ltr = collect_seq_arrays(ds_train, args.max_samples, args.seq_max_len, gp)
    Xva, Lva = collect_seq_arrays(ds_val, args.max_samples // 2, args.seq_max_len, gp)

    dlt = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ltr)), batch_size=args.batch_size, shuffle=True)
    dlv = DataLoader(TensorDataset(torch.from_numpy(Xva), torch.from_numpy(Lva)), batch_size=args.batch_size, shuffle=False)

    if args.baseline == "gru":
        model = SeqGRUPointAE(input_dim=2, hidden_dim=args.hidden_dim, latent_dim=args.latent_dim, num_layers=args.num_layers).to(device)
    else:
        model = SeqLSTMPointAE(input_dim=2, hidden_dim=args.hidden_dim, latent_dim=args.latent_dim, num_layers=args.num_layers).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * max(len(dlt), 1))

    best = float("inf")
    hist = {"train_loss": [], "val_loss": []}

    if args.eval_only:
        loaded = False
        if args.weights and os.path.isfile(args.weights):
            state = torch.load(args.weights, map_location=device)
            model.load_state_dict(state)
            loaded = True
        else:
            for cand in ["best.pth", "final.pth"]:
                pth = os.path.join(args.output_dir, cand)
                if os.path.isfile(pth):
                    state = torch.load(pth, map_location=device)
                    model.load_state_dict(state)
                    loaded = True
                    break
        if not loaded:
            print("Warning: no weights found; evaluating the current model.")
    else:
        for ep in range(1, args.epochs + 1):
            model.train()
            s = 0.0
            n = 0
            pbar = tqdm(dlt, desc=f"Epoch {ep}")
            for xb, lb in pbar:
                xb = xb.to(device)
                lb = lb.to(device)
                opt.zero_grad()
                yb, z = model(xb, lb)
                loss = masked_mse(yb, xb, lb)
                loss.backward()
                opt.step()
                sched.step()
                b = xb.size(0)
                s += float(loss.item()) * b
                n += b
                pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
            tl = s / max(n, 1)
            hist["train_loss"].append(tl)

            model.eval()
            with torch.no_grad():
                s = 0.0
                n = 0
                for xb, lb in dlv:
                    xb = xb.to(device)
                    lb = lb.to(device)
                    yb, z = model(xb, lb)
                    loss = masked_mse(yb, xb, lb)
                    b = xb.size(0)
                    s += float(loss.item()) * b
                    n += b
                vl = s / max(n, 1)
            hist["val_loss"].append(vl)

            if vl < best - 1e-7:
                best = vl
                torch.save(model.state_dict(), os.path.join(args.output_dir, "best.pth"))

            if ep % 10 == 0:
                torch.save({
                    "epoch": ep,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                    "scheduler_state_dict": sched.state_dict(),
                    "history": hist,
                    "best_val_loss": best,
                    "args": vars(args)
                }, os.path.join(args.output_dir, f"checkpoint_{ep}.pth"))

        torch.save(model.state_dict(), os.path.join(args.output_dir, "final.pth"))
        with open(os.path.join(args.output_dir, "history.json"), "w") as f:
            json.dump(hist, f, indent=2)

    # Embedding retrieval evaluation (validation set sequences), skip downsample
    rng_noise = np.random.RandomState(int(args.dist_seed))
    def distort_seq(X: np.ndarray, sigma: float) -> np.ndarray:
        noise = rng_noise.normal(0.0, sigma, size=X.shape).astype(np.float32)
        return (X + noise).astype(np.float32)

    def get_embeddings(X: np.ndarray, L: np.ndarray) -> np.ndarray:
        if X.size == 0:
            return np.zeros((0, args.latent_dim), dtype=np.float32)
        model.eval()
        outs = []
        bs = max(1, int(args.embed_batch_size))
        with torch.no_grad():
            for i in tqdm(range(0, X.shape[0], bs), desc="Embed", leave=False):
                xb = torch.from_numpy(X[i:i + bs]).to(device)
                lb = torch.from_numpy(L[i:i + bs]).to(device)
                _, z = model(xb, lb)
                z = z.cpu().numpy()
                n = np.linalg.norm(z, axis=1, keepdims=True) + 1e-9
                outs.append((z / n).astype(np.float32))
        return np.concatenate(outs, axis=0) if outs else np.zeros((0, args.latent_dim), dtype=np.float32)

    def retrieval_metrics(Zq: np.ndarray, Zdb: np.ndarray, q_idx: np.ndarray, gal_idx: np.ndarray, temp: float = 0.05) -> dict:
        if Zq.size == 0 or Zdb.size == 0:
            return {"recall@1": float("nan"), "recall@5": float("nan"), "recall@10": float("nan"), "mrr": float("nan"), "mean_rank": float("nan"), "margin@1": float("nan"), "nll": float("nan"), "auc": float("nan"), "queries": 0, "gallery": 0}
        Zq = Zq.astype(np.float32); Zdb = Zdb.astype(np.float32)
        sims = Zdb @ Zq.T
        Q = sims.shape[1]
        ranks = []; rr = []; r1=r5=r10=0; margins=[]; nlls=[]; aucs=[]
        gal_pos = {j: i for i, j in enumerate(gal_idx.tolist())}
        for qi in range(Q):
            s = sims[:, qi]
            order = np.argsort(s)[::-1]
            gt = gal_pos.get(int(q_idx[qi]), None)
            if gt is None:
                continue
            pos = int(np.where(order == gt)[0][0])
            ranks.append(pos + 1); rr.append(1.0/float(pos+1))
            if pos==0: r1+=1
            if pos<5: r5+=1
            if pos<10: r10+=1
            pos_sim = float(s[gt]); neg_sims = s[np.arange(s.shape[0])!=gt]
            if neg_sims.size>0:
                margins.append(pos_sim - float(np.max(neg_sims)))
                m = float(np.max(s)); logits = (s - m) / max(temp,1e-8)
                exps = np.exp(logits); p = float(exps[gt]/np.sum(exps)); nlls.append(float(-np.log(max(p,1e-12))))
                aucs.append(float(np.mean(pos_sim > neg_sims)))
            else:
                margins.append(0.0); nlls.append(0.0); aucs.append(1.0)
        n = max(len(ranks),1)
        return {"recall@1": float(r1)/n, "recall@5": float(r5)/n, "recall@10": float(r10)/n, "mrr": float(np.mean(rr)) if rr else 0.0, "mean_rank": float(np.mean(ranks)) if ranks else 0.0, "margin@1": float(np.mean(margins)) if margins else 0.0, "nll": float(np.mean(nlls)) if nlls else 0.0, "auc": float(np.mean(aucs)) if aucs else 0.0, "queries": int(n), "gallery": int(len(gal_idx))}

    def jaccard_topk(Zq_a: np.ndarray, Zq_b: np.ndarray, Zdb: np.ndarray, k: int, q_idx: np.ndarray, gal_idx: np.ndarray) -> float:
        if Zq_a.size==0 or Zq_b.size==0 or Zdb.size==0: return float("nan")
        sims_a = Zdb @ Zq_a.T; sims_b = Zdb @ Zq_b.T
        G = sims_a.shape[0]; Q = sims_a.shape[1]; k = int(min(k, G))
        jac = []
        for qi in range(Q):
            oa = np.argsort(sims_a[:, qi])[::-1][:k]
            ob = np.argsort(sims_b[:, qi])[::-1][:k]
            sa = set(oa.tolist()); sb = set(ob.tolist())
            inter = len(sa & sb); uni = len(sa | sb)
            jac.append(float(inter) / float(max(uni, 1)))
        return float(np.mean(jac)) if jac else float("nan")

    # Build retrieval corpora
    L = int(args.seq_max_len)
    Z0 = get_embeddings(Xva, Lva)
    rng = np.random.RandomState(int(args.eval_seed))
    metrics = {}
    base_gal = np.arange(len(Z0))
    if args.eval_gallery_max < len(base_gal):
        base_gal = rng.choice(base_gal, size=args.eval_gallery_max, replace=False)
    base_q = base_gal if args.eval_queries >= len(base_gal) else rng.choice(base_gal, size=args.eval_queries, replace=False)

    for s in list(args.dist_sigmas):
        S_dist = distort_seq(Xva, float(s))
        Zt = get_embeddings(S_dist, Lva)
        gal_idx_t = base_gal if args.fixed_sampling else (np.arange(len(Zt)) if args.eval_gallery_max >= len(Zt) else rng.choice(np.arange(len(Zt)), size=args.eval_gallery_max, replace=False))
        q_idx_t = base_q if args.fixed_sampling else (gal_idx_t if args.eval_queries >= len(gal_idx_t) else rng.choice(gal_idx_t, size=args.eval_queries, replace=False))
        Zq_t = Z0[q_idx_t]; Zdb_t = Zt[gal_idx_t]
        mt = retrieval_metrics(Zq_t, Zdb_t, q_idx_t, gal_idx_t, temp=float(args.logit_temp))
        sigma_str = ("%.6f" % float(s)).rstrip('0').rstrip('.')
        metrics.update({
            f"retrieval_dist_s{sigma_str}_recall@1": mt["recall@1"],
            f"retrieval_dist_s{sigma_str}_mrr": mt["mrr"],
            f"retrieval_dist_s{sigma_str}_mean_rank": mt["mean_rank"],
            f"retrieval_dist_s{sigma_str}_margin@1": mt["margin@1"],
            f"retrieval_dist_s{sigma_str}_nll": mt["nll"],
            f"retrieval_dist_s{sigma_str}_auc": mt["auc"],
        })
        Zq_dist = get_embeddings(S_dist, Lva)[q_idx_t]
        metrics[f"jaccard_dist_s{sigma_str}@%d" % int(args.jaccard_k)] = jaccard_topk(Zq_t, Zq_dist, Zdb_t, int(args.jaccard_k), q_idx_t, gal_idx_t)

    with open(os.path.join(args.output_dir, "retrieval_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("Retrieval:", json.dumps(metrics))


if __name__ == "__main__":
    main()
