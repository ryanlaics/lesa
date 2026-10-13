"""ACORN native graph with integer-row exact scoring and explicit components."""
from pathlib import Path
import ctypes as C,time,os
import numpy as np
from partial_topk import partial_topk
ROOT=Path(__file__).resolve().parent
F32=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');I64=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS');U8=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
def library():
 if os.environ.get('LESA_ACORN_WORKER_PID')!=str(os.getpid()):raise RuntimeError('ACORN requires its dedicated worker')
 if os.environ.get('LESA_OPENMP_LIBRARY'): C.CDLL(os.environ['LESA_OPENMP_LIBRARY'],mode=C.RTLD_GLOBAL)
 lib=C.CDLL(os.environ['LESA_ACORN_LIBRARY']);lib.acorn_error.restype=C.c_char_p
 lib.acorn_build.argtypes=[C.c_int64,C.c_int,F32,F32]+[C.c_int]*6;lib.acorn_build.restype=C.c_void_p
 lib.acorn_load.argtypes=[C.c_char_p,F32];lib.acorn_load.restype=C.c_void_p
 lib.acorn_save.argtypes=[C.c_void_p,C.c_char_p];lib.acorn_save.restype=C.c_int
 lib.acorn_free.argtypes=[C.c_void_p]
 lib.acorn_query_bitmap.argtypes=[C.c_void_p,F32,U8,C.c_int,C.c_int,I64,F32];lib.acorn_query_bitmap.restype=C.c_int
 return lib
class CorrectedACORN:
 def __init__(self,x,xy,path,gamma,build=False):
  self.lib=library();self.handle=None;self.x=np.ascontiguousarray(x,dtype=np.float32);self.xy=np.ascontiguousarray(xy,dtype=np.float32);self.n,self.d=self.x.shape;self.gamma=int(gamma);self.path=Path(path)
  if build:
   assert self.xy.shape == (self.n,2)
   assert self.x.dtype == np.float32 and self.x.flags.c_contiguous
   self.handle=self.lib.acorn_build(self.n,self.d,self.x,self.xy,32,self.gamma,64,200,42,1)
   if not self.handle:raise RuntimeError(self.lib.acorn_error().decode())
   if self.lib.acorn_save(self.handle,str(self.path).encode())<0:raise RuntimeError(self.lib.acorn_error().decode())
  else:self.handle=self.lib.acorn_load(str(self.path).encode(),self.xy)
  if not self.handle:raise RuntimeError(self.lib.acorn_error().decode())
 def query(self,raw,win,ef,k=10):
  start=time.perf_counter_ns();q=np.asarray(raw,dtype=np.float32);norm=np.linalg.norm(q);q=np.ascontiguousarray(q/norm if norm>1e-12 else q)
  t=time.perf_counter_ns();x0,y0,x1,y1=np.asarray(win,dtype=np.float64);mask=(self.xy[:,0]>=x0)&(self.xy[:,0]<=x1)&(self.xy[:,1]>=y0)&(self.xy[:,1]<=y1);matches=int(np.count_nonzero(mask));bitmap=time.perf_counter_ns()-t
  exact=matches/self.n<1/self.gamma;graph=0;comparison=0
  if exact:
   t=time.perf_counter_ns();pos=np.flatnonzero(mask);scores=self.x[pos]@q;ids=partial_topk(pos,scores,k)[0].tolist();comparison=time.perf_counter_ns()-t
  else:
   labels=np.full(k,-1,dtype=np.int64);scores=np.full(k,-np.inf,dtype=np.float32);t=time.perf_counter_ns();n=self.lib.acorn_query_bitmap(self.handle,q,mask.view(np.uint8),k,int(ef),labels,scores);graph=time.perf_counter_ns()-t
   if n<0:raise RuntimeError(self.lib.acorn_error().decode())
   ids=labels[labels>=0].tolist()
  if len(ids)!=len(set(ids)) or any(not mask[i] for i in ids):raise RuntimeError('ACORN returned duplicate or window nonmatch')
  total=(time.perf_counter_ns()-start)/1e6
  return ids,dict(latency_ms=total,execution_ms=total,planning_ms=0.,bitmap_ms=bitmap/1e6,graph_ms=graph/1e6,exact_comparison_ms=comparison/1e6,without_bitmap_ms=total-bitmap/1e6,other_ms=total-(bitmap+graph+comparison)/1e6,bitmap_match_count=matches,final_path='location_first' if exact else 'hnsw',exact=exact,probe_rounds=0,fallback=False,probe_trace='[]',probe_ms=graph/1e6,wasted_probe_ms=0.,gamma=self.gamma,ef=int(ef),prefilter_threshold=1/self.gamma)
 def close(self):
  if self.handle:self.lib.acorn_free(self.handle);self.handle=None
