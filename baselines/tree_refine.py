"""Final array-ID tree operators, extracted without changing method bodies. k=10."""
import numpy as np
import time
from scipy.spatial import cKDTree
from rtree import index
from runtime import normalize, window_mask
from partial_topk import partial_topk
from .point_quadtree import PythonPointQuadtree
ns={'PythonPointQuadtree':PythonPointQuadtree}
class Trees:
 def __init__(self,a):
  self.a=a;self.rt=index.Index()
  t=time.monotonic()
  for i,(x,y) in enumerate(a.locs):self.rt.insert(i,(float(x),float(y),float(x),float(y)))
  self.kd=cKDTree(a.locs);self.qt=ns['PythonPointQuadtree'](a.locs,64,20)
  print('TREE BUILD',a.N,time.monotonic()-t,flush=True)
 def ids(self,name,w):
  w=np.asarray(w,dtype=np.float64)
  if name=='RTree-Refine':return np.sort(self.rt.intersection_v(w[:2].reshape(1,2),w[2:].reshape(1,2))[0])
  if name=='Quadtree-Refine':
   bound=w.astype(np.float32);bound[:2]=np.nextafter(bound[:2],np.float32(-np.inf));bound[2:]=np.nextafter(bound[2:],np.float32(np.inf))
   ids=self.qt.query(bound);return ids[window_mask(self.a.locs[ids],w)]
  center=(w[:2].astype(float)+w[2:].astype(float))*.5;r=float(max(w[2:]-w[:2]))*.5
  ids=np.asarray(self.kd.query_ball_point(center,max(r+1e-7,1e-12),p=np.inf,eps=0,workers=1),dtype=np.int32)
  return np.sort(ids[window_mask(self.a.locs[ids],w)])
 def execute(self,name,raw,w,profile=False):
  start=time.perf_counter_ns();q=normalize(raw);t=time.perf_counter_ns();ids=self.ids(name,w);t1=time.perf_counter_ns();v=self.a.shapes[ids];t2=time.perf_counter_ns();scores=np.dot(v,q);t3=time.perf_counter_ns();out=partial_topk(ids,scores,10)[0].tolist();end=time.perf_counter_ns()
  meta=dict(latency_ms=(end-start)/1e6,planning_ms=0.,execution_ms=(end-start)/1e6,final_path='location_first',exact=True)
  if profile:meta.update(window_ids_ms=(t1-t)/1e6,gather_ms=(t2-t1)/1e6,score_ms=(t3-t2)/1e6,topk_ms=(end-t3)/1e6,matches=len(ids))
  return out,meta
