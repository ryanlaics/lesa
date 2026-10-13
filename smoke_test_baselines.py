"""Synthetic correctness checks; does not reproduce paper timings."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from types import SimpleNamespace
from baselines.tree_refine import Trees
from baselines.fused_joint import FusedJointBaseline
from baselines.shape_widen import ShapeWidenMixin
from runtime import normalize,window_mask
from partial_topk import partial_topk

def main():
 rng=np.random.default_rng(17)
 xy=rng.random((128,2)).astype(np.float32);xy[0]=0;xy[1]=1
 x=rng.normal(size=(128,8)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True);x[2:5]=x[0]
 a=SimpleNamespace(locs=xy,shapes=x,N=len(x));trees=Trees(a)
 for win in ([0,0,1,1],[.2,.3,.7,.8],[0,0,0,0],[.45,.45,.46,.46]):
  ids=np.flatnonzero(window_mask(xy,win));expected=partial_topk(ids,x[ids]@normalize(x[0]),10)[0].tolist()
  for name in ('RTree-Refine','KDTree-Refine','Quadtree-Refine'):
   got,_=trees.execute(name,x[0],win);assert got==expected,(name,win,got,expected)
 trees.rt.close()
 f=FusedJointBaseline(np.arange(len(x)),x,xy,probe_budget=32)
 f.index.index.set_num_threads(1)
 _,ids,meta=f.execute(x[0],[.5,.5],[0,0,1,1]);assert len(ids)==10 and all(0<=i<128 for i in ids)
 class Fixture(ShapeWidenMixin):
  def _execute_shape_first(self,q,w,budget,k=10,return_stats=True):return list(range(min(k,budget))),dict(shape_probe_count=budget,filtered_count=min(k,budget))
 _,ids,meta=Fixture().shape_widen_baseline(x[0],[0,0,1,1],probe_budgets=(2,5,10),return_meta=True)
 assert len(ids)==10 and meta['rounds']==3
 print('PASS: tree IDs/top-k on broad, narrow, boundary and empty windows; Fused-Joint interface; widening control flow')
if __name__=='__main__':main()
