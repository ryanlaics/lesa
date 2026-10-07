"""Exercise CGE training, HBR window access, and both AQO access orders."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from model.shape_autoencoder import LightShapeAutoencoder64, ShapeAutoencoderLoss
from utils.data_processing import GeometryProcessor
from utils.cge_views import render_batch_from_items
from geoshape_core import GeoShapeSystem

def main():
    torch.set_num_threads(1);torch.manual_seed(42);np.random.seed(42)
    records=[dict(id=str(i),type='polygon',coords=[[0,0],[1+i*.1,0],[1+i*.1,1],[0,1],[0,0]],centroid=[.5,.5],bbox=[0,0,2,1]) for i in range(4)]
    processor=GeometryProcessor(64)
    clean=render_batch_from_items(records,processor,64,True)
    noisy=render_batch_from_items(records,processor,64,True,dict(apply_prob=1,jitter_rel=.005,vsplit_jitter_rel=.01,esplit_jitter_rel=.005,max_edge_splits=1))
    encoder=LightShapeAutoencoder64();recon,z=encoder(noisy)
    loss=ShapeAutoencoderLoss()(recon,clean);loss.backward()
    assert torch.isfinite(loss) and z.shape==(4,64)
    rng=np.random.default_rng(42);locations=rng.random((256,2),dtype=np.float32)
    vectors=rng.normal(size=(256,64)).astype(np.float32)
    vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
    engine=GeoShapeSystem(np.arange(256),vectors,locations,codebook_size=16,
        adaptive_cost_calibration_queries=4,adaptive_k_cap_multiplier=5000,
        adaptive_hbr_refine_margin_ms=-1,adaptive_cost_shape_penalty_ms=1,
        adaptive_head_guard_results=1,shape_exact_scan_fraction=.03)
    for window in [(0,0,1,1),(.2,.2,.5,.6),(.99,.99,1,1)]:
        target=vectors[7]
        _,loc=engine.static_location_first(target,window,k=10)
        assert loc==engine.get_ground_truth(target,window,k=10)
        _,shape=engine.static_shape_first(target,window,k=10)
        elapsed,ids,route,_,_=engine.adaptive_optimizer(target,window,k=10,return_route=True)
        assert elapsed>=0 and len(ids)<=10 and route in {'loc','shape'}
        for result in [shape,ids]:
            pts=locations[result]
            assert ((pts[:,0]>=window[0]) & (pts[:,0]<=window[2]) & (pts[:,1]>=window[1]) & (pts[:,1]<=window[3])).all()
    print('PASS: CGE forward/backward, HBR exact spatial filtering, Shape-First spatial validity, and AQO execution.')

if __name__=='__main__':main()
