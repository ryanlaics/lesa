"""Portable input adapter for the extracted LESA operators; see PROVENANCE.json."""
import argparse,hashlib,json,types
from pathlib import Path
import numpy as np
from types import SimpleNamespace
import runtime as rt
from hilbert_encoder import HilbertEncoder

def build_index(coordinates,vectors,cache):
    coordinates=np.ascontiguousarray(coordinates,dtype=np.float32)
    vectors=np.ascontiguousarray(vectors,dtype=np.float32)
    if coordinates.ndim!=2 or coordinates.shape[1]!=2 or vectors.ndim!=2 or len(vectors)!=len(coordinates) or not len(vectors):
        raise ValueError('Expected coordinates[N,2] and vectors[N,d], N>0')
    if not np.isfinite(coordinates).all() or not np.isfinite(vectors).all() or np.any(coordinates<0) or np.any(coordinates>1):
        raise ValueError('Finite arrays required; normalize anchors per axis to [0,1] before loading')
    if not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-5):
        raise ValueError('Supply unit-normalized CGE vectors (float32)')
    a=SimpleNamespace(N=len(vectors),dataset='input',shapes=vectors,locs=coordinates,all_locs=coordinates,all_ids=np.arange(len(vectors)))
    a.hilbert=HilbertEncoder(num_bits=32,lon_range=(0,1.00001),lat_range=(0,1.00001))
    a.keys=a.hilbert.encode_batch(coordinates);a.h_ids_np=np.argsort(a.keys,kind='stable').astype(np.int32)
    a=rt.set_grain(a,10)
    # Isolate graph caches by their exact input values.
    digest=hashlib.sha256(vectors.tobytes()+coordinates.tobytes()).hexdigest()
    rt.DEDUP=Path(cache)/digest
    graph,_,_,inverse,_=rt.unique_index(a,'input',M=32,ef_construction=200)
    perm=a.h_ids_np.copy();a.perm=perm;a.inv=np.empty(a.N,dtype=np.int32);a.inv[perm]=np.arange(a.N,dtype=np.int32)
    a.shapes=np.ascontiguousarray(vectors[perm]);a.locs=a.all_locs=np.ascontiguousarray(coordinates[perm]);a.all_ids=a.all_ids[perm];a.keys=a.keys[perm]
    a.h_ids_np=np.arange(a.N,dtype=np.int32);a.is_clustered=True;a.current_analysis=None
    a._execute_location_first=types.MethodType(rt.cluster_lf,a)
    a.dedup_operator=rt.DirectSingletonProbe(a,graph,inverse);a.probe_budget_limit=graph.get_current_count();a.dedup_context=None;a.probe_ef_min=10
    return a

def load_engine(a,model,curve):
    model=json.loads(Path(model).read_text())
    return rt.Engine(a,model['coefficients'],Path(curve),beta=1,analysis=rt.storage_analyze)

def query(engine,vector,window,k=10):
    window=np.asarray(window,dtype=float)
    if window.shape!=(4,) or not np.isfinite(window).all() or window[0]>window[2] or window[1]>window[3] or k<1:
        raise ValueError('Window must be [xmin,ymin,xmax,ymax], k>=1')
    if window[2]<0 or window[3]<0 or window[0]>1 or window[1]>1:return [],{'empty_window':True}
    window=np.clip(window,0,1)
    ids,stats=engine.execute(vector,window,'Prog-est',0,k=k)
    return engine.a.perm[np.asarray(ids,dtype=int)].tolist(),stats

def main():
    p=argparse.ArgumentParser(description='Run LESA on prepared arrays and saved calibration')
    p.add_argument('--data',type=Path,required=True,help='NPZ: coordinates[N,2], vectors[N,d]')
    p.add_argument('--queries',type=Path,required=True,help='NPZ: queries[Q,d], windows[Q,4]')
    p.add_argument('--model',type=Path,required=True,help='JSON: coefficients=[a0,a_scan,a_match]')
    p.add_argument('--curve',type=Path,required=True,help='Saved probe cost CSV for this corpus and k')
    p.add_argument('--cache',type=Path,default=Path('artifacts'))
    p.add_argument('--output',type=Path,default=Path('results.json'))
    p.add_argument('--k',type=int,default=10);args=p.parse_args()
    z=np.load(args.data,allow_pickle=False);a=build_index(z['coordinates'],z['vectors'],args.cache)
    engine=load_engine(a,args.model,args.curve);q=np.load(args.queries,allow_pickle=False)
    if len(q['queries'])!=len(q['windows']):raise ValueError('Mismatched query/window counts')
    out=[]
    for v,w in zip(q['queries'],q['windows']):
        ids,stats=query(engine,v,w,args.k);out.append(dict(ids=ids,stats=stats))
    args.output.write_text(json.dumps(out,indent=2))

if __name__=='__main__':main()
