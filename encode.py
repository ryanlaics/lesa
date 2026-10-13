"""Encode polygon/polyline coordinates with an existing trained CGE checkpoint."""
import argparse,json
import numpy as np
import torch
from cge import GeometryProcessor,create_shape_autoencoder

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--geometries',required=True,help='JSON list: {type: polygon|polyline, coords: [[x,y],...]}')
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--output',required=True,help='Output .npy, unit-normalized float32 rows')
    p.add_argument('--latent-dim',type=int,default=64)
    p.add_argument('--base-channels',type=int,default=32)
    args=p.parse_args();torch.set_num_threads(1)
    model=create_shape_autoencoder(latent_dim=args.latent_dim,base_channels=args.base_channels)
    weights=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if isinstance(weights,dict):
        for key in ('model_state_dict','state_dict'):
            if key in weights:weights=weights[key];break
    model.load_state_dict(weights);model.eval();processor=GeometryProcessor(img_size=64);vectors=[]
    with torch.inference_mode():
        for shape in json.load(open(args.geometries)):
            kind=shape['type']
            if kind not in ('polygon','polyline'):raise ValueError('Only polygon or polyline inputs are supported')
            coords=processor.canonicalize_geometry(np.asarray(shape['coords'],dtype=np.float32),apply_pca=kind=='polygon')
            image=processor.render_geometry_single_channel(coords,kind).astype(np.float32)/255.
            z=model.encode(torch.from_numpy(image)[None,None])
            vectors.append(torch.nn.functional.normalize(z,dim=1).numpy()[0])
    if not vectors:raise ValueError('No input geometries')
    np.save(args.output,np.asarray(vectors,dtype=np.float32))

if __name__=='__main__':main()
