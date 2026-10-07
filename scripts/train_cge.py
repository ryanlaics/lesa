"""Train CGE using clean targets and geometry-corrupted inputs."""
import argparse
import json
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from model.shape_autoencoder import LightShapeAutoencoder64, ShapeAutoencoderLoss
from utils.data_processing import GeometryProcessor
from utils.cge_views import render_batch_from_items
from utils.io import load_records

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True)
    parser.add_argument('--val', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2:
        parser.error('epochs must be positive and batch-size must be at least two')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    train, val = load_records(args.train), load_records(args.val)
    if len(train)<2:
        parser.error('training requires at least two geometries')
    processor = GeometryProcessor(img_size=64)
    model = LightShapeAutoencoder64(latent_dim=64).to(args.device)
    loss_fn = ShapeAutoencoderLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs*((len(train)+args.batch_size-1)//args.batch_size))
    apply_pca = {'__default__': True, 'polyline': False}
    corruption = dict(apply_prob=0.3, jitter_rel=0.005, vsplit_jitter_rel=0.01,
        esplit_jitter_rel=0.005, max_edge_splits=1, polyline_jitter_scale=0.5,
        polyline_disable_edge_split=True)
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    best = float('inf'); history = []
    for epoch in range(args.epochs):
        model.train(); order = np.random.permutation(len(train)); losses = []
        batches=[order[i:i+args.batch_size] for i in range(0,len(order),args.batch_size)]
        if len(batches[-1])==1 and len(batches)>1:
            batches[-2]=np.concatenate([batches[-2],batches.pop()])
        for idx in batches:
            items = [train[i] for i in idx]
            clean = render_batch_from_items(items, processor, 64, apply_pca).to(args.device)
            noisy = render_batch_from_items(items, processor, 64, apply_pca, corruption).to(args.device)
            recon, _ = model(noisy); loss = loss_fn(recon, clean)
            optimizer.zero_grad(); loss.backward(); optimizer.step(); scheduler.step()
            losses.append(float(loss.detach()))
        model.eval(); val_sum=0.0
        with torch.no_grad():
            for start in range(0,len(val),args.batch_size):
                items=val[start:start+args.batch_size]
                x=render_batch_from_items(items,processor,64,apply_pca).to(args.device)
                recon,_=model(x); val_sum+=float(loss_fn(recon,x))*len(items)
        val_loss=val_sum/len(val)
        row=dict(epoch=epoch+1,train_loss=float(np.mean(losses)),val_loss=val_loss)
        history.append(row); print(json.dumps(row),flush=True)
        if val_loss<best:
            best=val_loss; torch.save(model.state_dict(),output/'shape_autoencoder_best.pth')
    (output/'train_history.json').write_text(json.dumps(history,indent=2))

if __name__=='__main__':
    main()
