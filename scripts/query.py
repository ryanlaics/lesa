"""Encode a geometry corpus, build LESA, and execute a window/shape query."""
import argparse
import json
import random
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from geoshape_core import GeoShapeSystem
from utils.io import load_records, load_encoder, encode_records, normalize_locations

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus',required=True)
    parser.add_argument('--weights',required=True)
    parser.add_argument('--dataset',choices=['OSM-NY','OSM-SG','MS-Bldg.','HydroLAKES'],default='OSM-NY')
    parser.add_argument('--target-index',type=int,default=0)
    parser.add_argument('--target',help='Optional JSONL file containing an ad-hoc target geometry')
    parser.add_argument('--window',type=float,nargs=4,required=True,metavar=('XMIN','YMIN','XMAX','YMAX'))
    parser.add_argument('--k',type=int,default=10)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if args.k<1 or not all(0<=x<=1 for x in args.window) or args.window[0]>args.window[2] or args.window[1]>args.window[3]:
        parser.error('k must be positive; window must be ordered and inside [0,1]^2')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(1)
    records=load_records(args.corpus);model=load_encoder(args.weights)
    vectors=encode_records(model,records);locations,lower,span=normalize_locations(records)
    config=json.loads((Path(__file__).resolve().parents[1]/'config.json').read_text())
    params=config['query_engine']; params['codebook_size']=min(params['codebook_size'],len(records))
    geo=GeoShapeSystem([r['id'] for r in records],vectors,locations,seed=args.seed,
        adaptive_shape_probe_safety=config['eta'][args.dataset],**params)
    if args.target:
        target=encode_records(model,load_records(args.target)[:1])[0]
    else:
        if not 0<=args.target_index<len(records):parser.error('target-index is out of range')
        target=vectors[args.target_index]
    elapsed,indices,route,stats,meta=geo.adaptive_optimizer(target,tuple(args.window),k=args.k,return_route=True)
    print(json.dumps(dict(route=route,latency_ms=elapsed*1000,
        result_ids=[records[i]['id'] for i in indices],normalization=dict(lower=lower.tolist(),span=span.tolist())),indent=2))

if __name__=='__main__':main()
