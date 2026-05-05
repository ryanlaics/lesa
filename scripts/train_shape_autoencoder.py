#!/usr/bin/env python3
"""
Train 64x64 shape autoencoder models on OSM geometry data.
"""

import os
import sys
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
# import matplotlib.pyplot as plt
# from tqdm import tqdm
class DummyTqdm:
    def __init__(self, iterable, **kwargs):
        self.iterable = iterable
    def __iter__(self):
        return iter(self.iterable)
    def set_postfix(self, *args, **kwargs):
        pass

def tqdm(iterable, **kwargs):
    return DummyTqdm(iterable, **kwargs)
import argparse
from pathlib import Path
from datetime import datetime
import logging

# Add project root to import path.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.dataset import OSMDataset
from utils.data_processing import GeometryProcessor
from model.shape_autoencoder import LightShapeAutoencoder64, ShapeAutoencoderLoss, LightShapeVAE64, ShapeVAELoss, ContrastiveShapeEncoder64, InfoNCELoss

# Configure logging.
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def normalize_baseline_name(baseline: str) -> str:
    baseline = str(baseline).lower()
    if baseline == 'dae':
        return 'cge'
    return baseline


def baseline_is_contrastive(baseline: str) -> bool:
    return str(baseline).lower() in {'contrastive', 'cl_novel'}


def baseline_display_name(baseline: str) -> str:
    mapping = {
        'cge': 'CGE',
        'ae': 'AE',
        'vae': 'VAE',
        'contrastive': 'CL',
        'cl_novel': 'CL_novel',
    }
    return mapping.get(str(baseline).lower(), str(baseline))


def baseline_uses_canonicalization(baseline: str, no_canonicalization: bool) -> bool:
    baseline = normalize_baseline_name(baseline)
    return baseline == 'cge' and not no_canonicalization


def baseline_uses_geometric_denoising(baseline: str) -> bool:
    baseline = normalize_baseline_name(baseline)
    return baseline == 'cge'


def is_polyline_geom(geom_type: str) -> bool:
    return str(geom_type).lower() in {'polyline', 'linestring', 'multilinestring', 'line'}


def resolve_shape_apply_pca(shape_apply_pca, geom_type: str) -> bool:
    if isinstance(shape_apply_pca, dict):
        gt = str(geom_type).lower()
        if gt in shape_apply_pca:
            return bool(shape_apply_pca[gt])
        return bool(shape_apply_pca.get('__default__', True))
    return bool(shape_apply_pca)


def resolve_corruption_cfg(corruption_cfg, geom_type: str):
    if corruption_cfg is None:
        return None
    cfg = dict(corruption_cfg)
    if is_polyline_geom(geom_type):
        scale = float(cfg.get('polyline_jitter_scale', 1.0))
        cfg['jitter_rel'] = float(cfg['jitter_rel']) * scale
        cfg['vsplit_jitter_rel'] = float(cfg['vsplit_jitter_rel']) * scale
        cfg['esplit_jitter_rel'] = float(cfg['esplit_jitter_rel']) * scale
        if bool(cfg.get('polyline_disable_edge_split', False)):
            cfg['max_edge_splits'] = 0
    cfg.pop('polyline_jitter_scale', None)
    cfg.pop('polyline_disable_edge_split', None)
    return cfg


def ensure_image_batch(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    images = images.to(device)
    if len(images.shape) == 3:
        images = images.unsqueeze(1)
    return images


def augment_contrastive_rasters(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    Contrastive baseline uses raster-domain perturbations only.

    This keeps CL in the original-orientation image regime instead of
    inheriting CGE's geometry-level denoising pipeline.
    """
    images = ensure_image_batch(images, device)
    dropout_mask = (torch.rand_like(images) > 0.05).float()
    noise = torch.randn_like(images) * 0.03
    augmented = images * dropout_mask + noise
    return torch.clamp(augmented, 0.0, 1.0)


def rotate_coords_random(coords: np.ndarray, max_deg: float) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32)
    if len(coords) == 0 or float(max_deg) <= 0:
        return coords
    angle = np.deg2rad(np.random.uniform(-float(max_deg), float(max_deg)))
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    center = np.mean(coords, axis=0, keepdims=True)
    centered = coords - center
    return (centered @ rot.T + center).astype(np.float32)


def render_batch_from_items(items, geometry_processor, img_size, apply_pca, corruption_cfg=None, rotation_deg: float = 0.0) -> torch.Tensor:
    arr = []
    for item in items:
        coords = np.asarray(item.get('coords', []), dtype=np.float32)
        geom_type = item.get('type', 'polyline')
        item_apply_pca = resolve_shape_apply_pca(apply_pca, geom_type)
        item_corruption_cfg = resolve_corruption_cfg(corruption_cfg, geom_type)
        if float(rotation_deg) > 0 and coords.shape[0] > 1:
            coords = rotate_coords_random(coords, float(rotation_deg))
        if item_corruption_cfg is not None and coords.shape[0] > 1:
            coords = geometry_processor.apply_composite_augmentations(
                coords,
                geom_type=geom_type,
                apply_prob=float(item_corruption_cfg['apply_prob']),
                jitter_rel=float(item_corruption_cfg['jitter_rel']),
                vsplit_jitter_rel=float(item_corruption_cfg['vsplit_jitter_rel']),
                esplit_jitter_rel=float(item_corruption_cfg['esplit_jitter_rel']),
                max_edge_splits=int(item_corruption_cfg['max_edge_splits']),
            )
        processed = geometry_processor.process_geometry(
            item,
            apply_pca=item_apply_pca,
            apply_rotation=False,
            coords_override=coords,
        )
        image = processed['image']
        if image.ndim == 2:
            image = image[None]
        arr.append(image.astype(np.float32))
    if not arr:
        return torch.zeros((0, 1, img_size, img_size), dtype=torch.float32)
    return torch.from_numpy(np.stack(arr, axis=0)).float()


def custom_collate_fn(batch):
    """Custom collate function for variable-length geometry records."""
    # Separate fields by type.
    images = []
    geometry_types = []
    osm_ids = []
    indices = []
    items = []
    
    for item in batch:
        images.append(item['image'])
        geometry_types.append(item['geometry_type'])
        osm_ids.append(item['osm_id'])
        indices.append(item['index'])
        items.append(item['item'])
    
    # Stack image tensors.
    images = torch.stack(images, dim=0)
    
    return {
        'image': images,
        'geometry_type': geometry_types,
        'osm_id': osm_ids,
        'index': indices,
        'item': items
    }


def train_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    scheduler,
    device,
    epoch,
    geometry_processor,
    img_size,
    apply_pca,
    corruption_cfg=None,
):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    for batch_idx, batch in enumerate(pbar):
        images = ensure_image_batch(batch['image'], device)
        if corruption_cfg is not None:
            input_images = render_batch_from_items(
                batch['item'],
                geometry_processor,
                img_size,
                apply_pca,
                corruption_cfg=corruption_cfg,
            ).to(device)
        else:
            input_images = images
        
        # Forward pass.
        reconstructed, z = model(input_images)
        
        # Compute reconstruction loss.
        loss = criterion(reconstructed, images)
        
        # Backward pass.
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update learning rate.
        if scheduler:
            scheduler.step()
        
        # Accumulate loss.
        total_loss += loss.item()
        num_batches += 1
        
        # Update progress bar.
        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}'
        })
    
    avg_loss = total_loss / num_batches
    return avg_loss


def validate_epoch(model, dataloader, criterion, device):
    """Validate for one epoch."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in dataloader:
            images = ensure_image_batch(batch['image'], device)
            
            # Forward pass.
            reconstructed, z = model(images)
            
            # Compute reconstruction loss.
            loss = criterion(reconstructed, images)
            
            # Accumulate loss.
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    return avg_loss


def save_sample_images(model, dataloader, device, output_dir, epoch, num_samples=8):
    """Save sample reconstruction images."""
    return
    # model.eval()
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            
            # Add channel dimension.
            if len(images.shape) == 3:
                images = images.unsqueeze(1)
            
            # Keep the first num_samples examples.
            images = images[:num_samples]
            
            # Forward pass.
            out = model(images)
            if isinstance(out, tuple):
                # AE: (recon, z); VAE: (recon, z, mu, logvar)
                reconstructed = out[0]
            else:
                # Contrastive models only output embeddings, so skip reconstructions.
                return
            
            # Create comparison figure.
            fig, axes = plt.subplots(2, num_samples, figsize=(num_samples * 2, 4))
            
            for i in range(num_samples):
                # Original image.
                orig_img = images[i, 0].cpu().numpy()
                axes[0, i].imshow(orig_img, cmap='gray')
                axes[0, i].set_title('Original')
                axes[0, i].axis('off')
                
                # Reconstructed image.
                recon_img = reconstructed[i, 0].cpu().numpy()
                axes[1, i].imshow(recon_img, cmap='gray')
                axes[1, i].set_title('Reconstructed')
                axes[1, i].axis('off')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'samples_epoch_{epoch}.png'), dpi=150, bbox_inches='tight')
            plt.close()
            break


def main():
    parser = argparse.ArgumentParser(description='Train shape autoencoder models.')
    parser.add_argument('--data_dir', type=str, default=str(Path(__file__).resolve().parents[1] / 'data' / 'newyork_nonpoint'), help='Dataset directory.')
    parser.add_argument('--output_dir', type=str, default='outputs/rq1_final_nonpoint/osm_ny/dae', help='Output directory.')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size.')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs.')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate.')
    parser.add_argument('--latent_dim', type=int, default=64, help='Latent dimension.')
    parser.add_argument('--save_interval', type=int, default=10, help='Checkpoint save interval.')
    parser.add_argument('--device', type=str, default='auto', help='Device.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed.')
    parser.add_argument('--img_size', type=int, default=64, help='Image size; default is 64.')
    parser.add_argument('--use_noise', action='store_true', help='Enable geometry-denoising inputs for CGE/DAE.')
    parser.add_argument('--no_denoise', action='store_true', help='Disable CGE geometry denoising for the No-Denoise ablation.')
    parser.add_argument('--no_canonicalization', action='store_true', help='Disable PCA canonicalization for the No-Canon ablation.')
    parser.add_argument('--baseline', type=str, default='cge', choices=['cge', 'dae', 'ae', 'vae', 'contrastive', 'cl_novel'])
    parser.add_argument('--beta_kl', type=float, default=1e-3)
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--proj_dim', type=int, default=64)
    parser.add_argument('--augment_prob', type=float, default=0.3, help='Probability of applying geometry corruption.')
    parser.add_argument('--jitter_rel', type=float, default=0.005, help='Vertex-jitter strength relative to shape scale.')
    parser.add_argument('--vsplit_jitter_rel', type=float, default=0.01, help='Vertex-split displacement relative to shape scale.')
    parser.add_argument('--esplit_jitter_rel', type=float, default=0.005, help='Edge-split displacement relative to shape scale.')
    parser.add_argument('--max_edge_splits', type=int, default=1, help='Maximum number of edge-split insertions per sample.')
    parser.add_argument('--polyline_no_canonicalization', action=argparse.BooleanOptionalAction, default=True, help='Disable PCA canonicalization for polylines.')
    parser.add_argument('--polyline_jitter_scale', type=float, default=0.5, help='Polyline scale factor for jitter, vertex split, and edge split.')
    parser.add_argument('--polyline_disable_edge_split', action=argparse.BooleanOptionalAction, default=True, help='Disable edge split for polylines.')
    parser.add_argument('--contrastive_geometric_augment', action='store_true', help='Use geometry-space augmentation for the CL variant instead of raster-only augmentation.')
    parser.add_argument('--contrastive_rotation_deg', type=float, default=0.0, help='Small random rotation for CL geometry augmentation, in degrees.')
    parser.add_argument('--robust_rate', type=float, default=0.2, help='Downsampling ratio.')
    parser.add_argument('--dist_sigma', type=float, default=0.001, help='Perturbation standard deviation.')
    parser.add_argument('--dist_sigmas', type=float, nargs='+', default=None, help='Multiple perturbation standard deviations overriding dist_sigma.')
    parser.add_argument('--skip_downsample', action='store_true', help='Evaluate perturbation only and skip downsampling.')
    parser.add_argument('--fixed_sampling', action='store_true', help='Reuse the same gallery/query split across perturbation levels.')
    parser.add_argument('--dist_seed', type=int, default=42, help='Perturbation-noise random seed.')
    parser.add_argument('--eval_only', action='store_true', help='Skip training and evaluate loaded weights only.')
    parser.add_argument('--weights', type=str, default=None, help='Model weights path for evaluation.')
    parser.add_argument('--embed_batch_size', type=int, default=1024, help='Embedding extraction batch size.')
    parser.add_argument('--eval_queries', type=int, default=500)
    parser.add_argument('--eval_gallery_max', type=int, default=5000)
    parser.add_argument('--eval_seed', type=int, default=42)
    parser.add_argument('--logit_temp', type=float, default=0.05)
    parser.add_argument('--jaccard_k', type=int, default=10)
    
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    args.baseline = normalize_baseline_name(args.baseline)
    if args.baseline == 'cl_novel':
        args.contrastive_geometric_augment = True
        if float(args.contrastive_rotation_deg) == 0.0:
            args.contrastive_rotation_deg = 5.0
    if not baseline_uses_geometric_denoising(args.baseline):
        if args.use_noise:
            logger.warning('baseline=%s does not use geometry denoising; ignoring --use_noise', baseline_display_name(args.baseline))
        if args.no_denoise:
            logger.warning('baseline=%s does not use geometry denoising; ignoring --no_denoise', baseline_display_name(args.baseline))
        if args.no_canonicalization:
            logger.warning('baseline=%s does not use PCA canonicalization by default; ignoring --no_canonicalization', baseline_display_name(args.baseline))
        args.use_noise = False
        args.no_denoise = False
        args.no_canonicalization = False
    elif args.no_denoise:
        args.use_noise = False
    elif not args.use_noise:
        args.use_noise = True
    
    # Set device.
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    logger.info(f'Using device: {device}')
    logger.info(f'baseline: {baseline_display_name(args.baseline)}')
    
    # Create output directory.
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create datasets.
    logger.info('Creating datasets...')
    stats = {}
    stats_path = Path(args.data_dir) / 'global_stats.json'
    if stats_path.exists():
        try:
            with stats_path.open('r', encoding='utf-8') as f:
                stats = json.load(f)
        except Exception:
            stats = {}
    processor = GeometryProcessor(img_size=args.img_size, global_stats=stats)
    default_shape_apply_pca = baseline_uses_canonicalization(args.baseline, args.no_canonicalization)
    shape_apply_pca = {
        '__default__': default_shape_apply_pca,
        'polyline': False if args.polyline_no_canonicalization else default_shape_apply_pca,
        'linestring': False if args.polyline_no_canonicalization else default_shape_apply_pca,
        'multilinestring': False if args.polyline_no_canonicalization else default_shape_apply_pca,
        'line': False if args.polyline_no_canonicalization else default_shape_apply_pca,
    }
    corruption_cfg = None
    if args.use_noise:
        corruption_cfg = {
            'apply_prob': float(args.augment_prob),
            'jitter_rel': float(args.jitter_rel),
            'vsplit_jitter_rel': float(args.vsplit_jitter_rel),
            'esplit_jitter_rel': float(args.esplit_jitter_rel),
            'max_edge_splits': int(args.max_edge_splits),
            'polyline_jitter_scale': float(args.polyline_jitter_scale),
            'polyline_disable_edge_split': bool(args.polyline_disable_edge_split),
        }
    contrastive_corruption_cfg = None
    if baseline_is_contrastive(args.baseline) and args.contrastive_geometric_augment:
        contrastive_corruption_cfg = {
            'apply_prob': float(args.augment_prob),
            'jitter_rel': float(args.jitter_rel),
            'vsplit_jitter_rel': float(args.vsplit_jitter_rel),
            'esplit_jitter_rel': float(args.esplit_jitter_rel),
            'max_edge_splits': int(args.max_edge_splits),
            'polyline_jitter_scale': float(args.polyline_jitter_scale),
            'polyline_disable_edge_split': bool(args.polyline_disable_edge_split),
        }
    logger.info(f'canonicalization(default): {default_shape_apply_pca}')
    logger.info(
        'type-aware CGE: polyline_no_canonicalization=%s polyline_jitter_scale=%.3f polyline_disable_edge_split=%s',
        bool(args.polyline_no_canonicalization),
        float(args.polyline_jitter_scale),
        bool(args.polyline_disable_edge_split),
    )
    logger.info(
        'contrastive variant: geometric_augment=%s rotation_deg=%.2f',
        bool(args.contrastive_geometric_augment),
        float(args.contrastive_rotation_deg),
    )
    logger.info(f'denoising: {bool(corruption_cfg is not None)}')

    # Select dataset files.
    train_file = 'train.jsonl'
    val_file = 'val.jsonl'

    logger.info(f'Using training file: {train_file}')
    logger.info(f'Using validation file: {val_file}')

    train_dataset = OSMDataset(
        data_dir=args.data_dir,
        dataset_type='shape',
        img_size=args.img_size,
        geometry_processor=processor,
        data_file=train_file,
        shape_apply_pca=shape_apply_pca,
    )

    val_dataset = OSMDataset(
        data_dir=args.data_dir,
        dataset_type='shape',
        split='val',
        img_size=args.img_size,
        geometry_processor=processor,
        data_file=val_file,
        shape_apply_pca=shape_apply_pca,
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=custom_collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=custom_collate_fn
    )
    
    logger.info(f'Training set size: {len(train_dataset)}')
    logger.info(f'Validation set size: {len(val_dataset)}')
    
    # Create model.
    logger.info('Creating model...')
    if args.baseline in ('cge', 'ae'):
        model = LightShapeAutoencoder64(latent_dim=args.latent_dim, base_channels=32).to(device)
        criterion = ShapeAutoencoderLoss()
    elif args.baseline == 'vae':
        model = LightShapeVAE64(latent_dim=args.latent_dim, base_channels=32).to(device)
        criterion = ShapeVAELoss(beta=args.beta_kl)
    elif baseline_is_contrastive(args.baseline):
        model = ContrastiveShapeEncoder64(latent_dim=args.latent_dim, proj_dim=args.proj_dim, base_channels=32).to(device)
        criterion = InfoNCELoss(temperature=args.temperature)
    else:
        raise ValueError(f'Unsupported baseline: {args.baseline}')
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Create learning-rate scheduler.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=args.epochs * len(train_loader)
    )
    
    logger.info(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')
    
    # Training history.
    train_history = {'train_loss': [], 'val_loss': []}
    best_val_loss = float('inf')

    # Train or evaluate only.
    if args.eval_only:
        logger.info('Skipping training and entering eval-only mode.')
        loaded = False
        if args.weights and os.path.isfile(args.weights):
            state = torch.load(args.weights, map_location=device)
            model.load_state_dict(state)
            logger.info(f'Loaded weights: {args.weights}')
            loaded = True
        else:
            for cand in ['shape_autoencoder_best.pth', 'final_model.pth']:
                pth = os.path.join(args.output_dir, cand)
                if os.path.isfile(pth):
                    state = torch.load(pth, map_location=device)
                    model.load_state_dict(state)
                    logger.info(f'Loaded weights: {pth}')
                    loaded = True
                    break
        if not loaded:
            raise FileNotFoundError('No trained weights found; eval_only will not evaluate a randomly initialized model.')
    else:
        logger.info('Starting training...')
        for epoch in range(1, args.epochs + 1):
            if baseline_is_contrastive(args.baseline):
                model.train()
                total_loss = 0.0
                num_batches = 0
                pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
                for batch in pbar:
                    if args.contrastive_geometric_augment:
                        x1 = render_batch_from_items(
                            batch['item'],
                            processor,
                            args.img_size,
                            shape_apply_pca,
                            corruption_cfg=contrastive_corruption_cfg,
                            rotation_deg=float(args.contrastive_rotation_deg),
                        ).to(device)
                        x2 = render_batch_from_items(
                            batch['item'],
                            processor,
                            args.img_size,
                            shape_apply_pca,
                            corruption_cfg=contrastive_corruption_cfg,
                            rotation_deg=float(args.contrastive_rotation_deg),
                        ).to(device)
                    else:
                        clean_views = render_batch_from_items(
                            batch['item'],
                            processor,
                            args.img_size,
                            shape_apply_pca,
                            corruption_cfg=None,
                        )
                        x1 = augment_contrastive_rasters(clean_views.clone(), device)
                        x2 = augment_contrastive_rasters(clean_views.clone(), device)
                    z1 = model(x1)
                    z2 = model(x2)
                    loss = criterion(z1, z2)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    if scheduler:
                        scheduler.step()
                    total_loss += loss.item()
                    num_batches += 1
                    pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
                train_loss = total_loss / max(num_batches, 1)
                val_loss = train_loss
            elif args.baseline == 'vae':
                model.train()
                total_loss = 0.0
                num_batches = 0
                pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
                for batch in pbar:
                    images = ensure_image_batch(batch['image'], device)
                    if corruption_cfg is not None:
                        input_images = render_batch_from_items(
                            batch['item'],
                            processor,
                            args.img_size,
                            shape_apply_pca,
                            corruption_cfg=corruption_cfg,
                        ).to(device)
                    else:
                        input_images = images
                    recon, z, mu, logvar = model(input_images)
                    loss = criterion(recon, images, mu, logvar)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    if scheduler:
                        scheduler.step()
                    total_loss += loss.item()
                    num_batches += 1
                    pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
                train_loss = total_loss / max(num_batches, 1)
                model.eval()
                with torch.no_grad():
                    total_val = 0.0
                    nb = 0
                    for batch in val_loader:
                        images = ensure_image_batch(batch['image'], device)
                        recon, z, mu, logvar = model(images)
                        loss = criterion(recon, images, mu, logvar)
                        total_val += loss.item()
                        nb += 1
                    val_loss = total_val / max(nb, 1)
            else:
                train_loss = train_epoch(
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    scheduler,
                    device,
                    epoch,
                    processor,
                    args.img_size,
                    shape_apply_pca,
                    corruption_cfg=corruption_cfg,
                )
                val_loss = validate_epoch(model, val_loader, criterion, device)
        
            # Record history.
            train_history['train_loss'].append(train_loss)
            train_history['val_loss'].append(val_loss)
            
            # Log progress.
            logger.info(f'Epoch {epoch}/{args.epochs}:')
            logger.info(f'  train_loss: {train_loss:.4f}')
            logger.info(f'  val_loss: {val_loss:.4f}')
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), os.path.join(args.output_dir, 'shape_autoencoder_best.pth'))
                logger.info(f'Saved best model (val_loss: {val_loss:.4f})')
            
            # Periodically save checkpoints and sample images.
            if epoch % args.save_interval == 0:
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'train_history': train_history,
                    'best_val_loss': best_val_loss,
                    'args': vars(args)
                }
                torch.save(checkpoint, os.path.join(args.output_dir, f'checkpoint_epoch_{epoch}.pth'))
                logger.info(f'Saved checkpoint: epoch {epoch}')
                
                if not baseline_is_contrastive(args.baseline):
                    save_sample_images(model, val_loader, device, args.output_dir, epoch)

    # Embedding retrieval evaluation on the validation set.
    logger.info('Starting embedding retrieval evaluation on the validation set...')
    def downsample_coords(coords: np.ndarray, rho: float) -> np.ndarray:
        coords = np.asarray(coords, dtype=np.float32)
        n = coords.shape[0]
        if n <= 2:
            return coords
        keep = max(2, int(round(n * (1.0 - rho))))
        idx = np.linspace(0, n - 1, num=keep, dtype=np.int64)
        return coords[idx]

    rng_noise = np.random.RandomState(int(args.dist_seed))
    def distort_coords(coords: np.ndarray, sigma: float) -> np.ndarray:
        coords = np.asarray(coords, dtype=np.float32)
        if coords.size == 0:
            return coords
        noise = rng_noise.normal(0.0, sigma, size=coords.shape).astype(np.float32)
        return coords + noise

    def build_images_from_items(items: list, geom_proc: GeometryProcessor, img_size: int, apply_pca: bool) -> np.ndarray:
        arr = []
        for it in items:
            r = geom_proc.process_geometry(it, apply_pca=apply_pca, apply_rotation=False)
            img = r['image']
            if img.ndim == 2:
                img = img[None]
            arr.append(img.astype(np.float32))
        if not arr:
            return np.zeros((0, 1, img_size, img_size), dtype=np.float32)
        return np.stack(arr, axis=0)

    def get_embeddings(images_np: np.ndarray) -> np.ndarray:
        if images_np.size == 0:
            return np.zeros((0, args.latent_dim if not baseline_is_contrastive(args.baseline) else args.proj_dim), dtype=np.float32)
        outs = []
        bs = max(1, int(args.embed_batch_size))
        with torch.no_grad():
            for i in range(0, images_np.shape[0], bs):
                xb = torch.from_numpy(images_np[i:i + bs]).to(device)
                if args.baseline in ('cge', 'ae'):
                    zb = model.encode(xb).cpu().numpy()
                elif args.baseline == 'vae':
                    mu, logvar = model.encode(xb)
                    zb = mu.cpu().numpy()
                else:
                    zb = model(xb).cpu().numpy()
                outs.append(zb)
        z = np.concatenate(outs, axis=0)
        n = np.linalg.norm(z, axis=1, keepdims=True) + 1e-9
        return (z / n).astype(np.float32)

    def retrieval_metrics(Zq: np.ndarray, Zdb: np.ndarray, q_idx: np.ndarray, gal_idx: np.ndarray, temp: float = 0.05) -> dict:
        if Zq.size == 0 or Zdb.size == 0:
            return {
                'recall@1': float('nan'), 'recall@5': float('nan'), 'recall@10': float('nan'),
                'mrr': float('nan'), 'mean_rank': float('nan'), 'margin@1': float('nan'), 'nll': float('nan'), 'auc': float('nan'),
                'queries': 0, 'gallery': 0
            }
        Zq = Zq.astype(np.float32); Zdb = Zdb.astype(np.float32)
        sims = Zdb @ Zq.T  # (G,Q)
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
        return {
            'recall@1': float(r1)/n, 'recall@5': float(r5)/n, 'recall@10': float(r10)/n,
            'mrr': float(np.mean(rr)) if rr else 0.0, 'mean_rank': float(np.mean(ranks)) if ranks else 0.0,
            'margin@1': float(np.mean(margins)) if margins else 0.0, 'nll': float(np.mean(nlls)) if nlls else 0.0, 'auc': float(np.mean(aucs)) if aucs else 0.0,
            'queries': int(n), 'gallery': int(len(gal_idx))
        }

    def jaccard_topk(Zq_a: np.ndarray, Zq_b: np.ndarray, Zdb: np.ndarray, k: int, q_idx: np.ndarray, gal_idx: np.ndarray) -> float:
        if Zq_a.size==0 or Zq_b.size==0 or Zdb.size==0: return float('nan')
        sims_a = Zdb @ Zq_a.T; sims_b = Zdb @ Zq_b.T
        G = sims_a.shape[0]; Q = sims_a.shape[1]; k = int(min(k, G))
        jac = []
        for qi in range(Q):
            oa = np.argsort(sims_a[:, qi])[::-1][:k]
            ob = np.argsort(sims_b[:, qi])[::-1][:k]
            sa = set(oa.tolist()); sb = set(ob.tolist())
            inter = len(sa & sb); uni = len(sa | sb)
            jac.append(float(inter) / float(max(uni, 1)))
        return float(np.mean(jac)) if jac else float('nan')

    # Collect original validation-set non-point items.
    items_val = []
    for i in range(len(val_dataset)):
        e = val_dataset[i]['item']
        if e.get('type') != 'point' and len(e.get('coords', [])) > 1:
            items_val.append(e)
        if len(items_val) >= args.eval_gallery_max:
            break
    rho = float(args.robust_rate)
    sigmas = list(args.dist_sigmas) if args.dist_sigmas is not None else [float(args.dist_sigma)]
    items_down = []
    items_dist_by_sigma = {s: [] for s in sigmas}
    for it in items_val:
        c = np.asarray(it.get('coords', []), dtype=np.float32)
        if not args.skip_downsample:
            d1 = downsample_coords(c, rho)
            it1 = dict(it); it1['coords'] = d1.tolist(); items_down.append(it1)
        for s in sigmas:
            d2 = distort_coords(c, float(s))
            it2 = dict(it); it2['coords'] = d2.tolist(); items_dist_by_sigma[s].append(it2)
    images_val_np = build_images_from_items(items_val, processor, args.img_size, shape_apply_pca)
    Z0 = get_embeddings(images_val_np)
    rng = np.random.RandomState(int(args.eval_seed))
    metrics = {}
    base_gal = np.arange(len(Z0))
    if args.eval_gallery_max < len(base_gal):
        base_gal = rng.choice(base_gal, size=args.eval_gallery_max, replace=False)
    base_q = base_gal if args.eval_queries >= len(base_gal) else rng.choice(base_gal, size=args.eval_queries, replace=False)
    if not args.skip_downsample:
        imgs_down = build_images_from_items(items_down, processor, args.img_size, shape_apply_pca)
        Zd = get_embeddings(imgs_down)
        gal_idx = base_gal if args.fixed_sampling else (np.arange(len(Zd)) if args.eval_gallery_max >= len(Zd) else rng.choice(np.arange(len(Zd)), size=args.eval_gallery_max, replace=False))
        q_idx = base_q if args.fixed_sampling else (gal_idx if args.eval_queries >= len(gal_idx) else rng.choice(gal_idx, size=args.eval_queries, replace=False))
        Zq = Z0[q_idx]; Zdb_d = Zd[gal_idx]
        md = retrieval_metrics(Zq, Zdb_d, q_idx, gal_idx, temp=float(args.logit_temp))
        rate_str = ("%.3f" % rho).rstrip('0').rstrip('.')
        metrics.update({
            f'retrieval_down_r{rate_str}_recall@1': md['recall@1'],
            f'retrieval_down_r{rate_str}_mrr': md['mrr'],
            f'retrieval_down_r{rate_str}_mean_rank': md['mean_rank'],
            f'retrieval_down_r{rate_str}_margin@1': md['margin@1'],
            f'retrieval_down_r{rate_str}_nll': md['nll'],
            f'retrieval_down_r{rate_str}_auc': md['auc'],
        })
        Zq_down = get_embeddings(imgs_down)[q_idx]
        metrics[f'jaccard_down_r{rate_str}@%d' % int(args.jaccard_k)] = jaccard_topk(Zq, Zq_down, Zdb_d, int(args.jaccard_k), q_idx, gal_idx)

    for s in sigmas:
        imgs_dist = build_images_from_items(items_dist_by_sigma[s], processor, args.img_size, shape_apply_pca)
        Zt = get_embeddings(imgs_dist)
        gal_idx_t = base_gal if args.fixed_sampling else (np.arange(len(Zt)) if args.eval_gallery_max >= len(Zt) else rng.choice(np.arange(len(Zt)), size=args.eval_gallery_max, replace=False))
        q_idx_t = base_q if args.fixed_sampling else (gal_idx_t if args.eval_queries >= len(gal_idx_t) else rng.choice(gal_idx_t, size=args.eval_queries, replace=False))
        Zq_t = Z0[q_idx_t]; Zdb_t = Zt[gal_idx_t]
        mt = retrieval_metrics(Zq_t, Zdb_t, q_idx_t, gal_idx_t, temp=float(args.logit_temp))
        sigma_str = ("%.3f" % float(s)).rstrip('0').rstrip('.')
        metrics.update({
            f'retrieval_dist_s{sigma_str}_recall@1': mt['recall@1'],
            f'retrieval_dist_s{sigma_str}_mrr': mt['mrr'],
            f'retrieval_dist_s{sigma_str}_mean_rank': mt['mean_rank'],
            f'retrieval_dist_s{sigma_str}_margin@1': mt['margin@1'],
            f'retrieval_dist_s{sigma_str}_nll': mt['nll'],
            f'retrieval_dist_s{sigma_str}_auc': mt['auc'],
        })
        Zq_dist = get_embeddings(imgs_dist)[q_idx_t]
        metrics[f'jaccard_dist_s{sigma_str}@%d' % int(args.jaccard_k)] = jaccard_topk(Zq_t, Zq_dist, Zdb_t, int(args.jaccard_k), q_idx_t, gal_idx_t)

    with open(os.path.join(args.output_dir, 'retrieval_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info('Retrieval evaluation: %s', json.dumps(metrics))
    
    # Save final model and training history in training mode.
    if not args.eval_only:
        torch.save(model.state_dict(), os.path.join(args.output_dir, 'final_model.pth'))
        with open(os.path.join(args.output_dir, 'train_history.json'), 'w') as f:
            json.dump(train_history, f, indent=2)
    
    logger.info('Training complete.')
    logger.info(f'Best validation loss: {best_val_loss:.4f}')


if __name__ == '__main__':
    main()
