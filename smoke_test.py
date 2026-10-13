"""Small correctness checks only; no paper benchmarks or performance claims."""
import tempfile,csv,json
from pathlib import Path
import numpy as np
from lesa import build_index,load_engine,query
import runtime as rt
from merged_scan import location_first,vector_scan

def main():
    rng=np.random.default_rng(17);unique=rng.normal(size=(32,8)).astype(np.float32);unique/=np.linalg.norm(unique,axis=1,keepdims=True)
    vectors=np.repeat(unique,4,axis=0);coords=rng.random((128,2)).astype(np.float32)
    # Include anchors exactly on the domain boundary and a duplicate-score tie.
    coords[0]=[0,0];coords[1]=[1,1]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);a=build_index(coords,vectors,tmp/'cache')
        curve=tmp/'curve.csv'
        with curve.open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=['N','k_prime','T_shape_ms','best_operator','sequential_ms']);wr.writeheader()
            for kp in range(1,33):wr.writerow(dict(N=128,k_prime=kp,T_shape_ms=kp,best_operator='hnsw',sequential_ms=1e9))
        model=tmp/'model.json';model.write_text(json.dumps({'coefficients':[0,0,0]}));engine=load_engine(a,model,curve)
        for w in ([0,0,1,1],[.1,.2,.8,.9],[0,0,0,0],[.4,.4,.41,.41]):
            q=vectors[0];an=rt.storage_analyze(a,w)
            x,_=location_first(a,q,w,an,10);y,_=vector_scan(a,q,w,10)
            assert x==y,(w,x,y)
            ids,stats=query(engine,q,w,10);assert ids==a.perm[np.asarray(y,dtype=int)].tolist()
            a.dedup_context=(np.asarray(w),an)
            got,count=a.dedup_operator.execute(q,np.asarray(w),32,1,10)
            assert got is not None and len(got)==len(y)
            assert np.all(rt.window_mask(a.locs[got],w))
            if y:assert np.all(a.shapes[got]@q>=min(a.shapes[y]@q)-1e-5)
        # Force progressive probing through the full dictionary using a broad window.
        engine.coef=np.array([1e6,0,0]);ids,stats=query(engine,vectors[0],[0,0,1,1],10);assert len(ids)==10 and stats['probe_rounds']>0
    print('PASS: scans, empty/boundary windows, ties, postings, progressive query and direct fallback')

if __name__=='__main__':main()
