import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[name]='1'
import numpy as np
import hnswlib
import csv,json,time,copy,types,itertools,inspect,textwrap,hashlib
from pathlib import Path
from types import SimpleNamespace
from partial_topk import partial_topk
from merged_scan import vector_scan as exact_scan
BASE=Path(__file__).resolve().parent
DEDUP=BASE/'artifacts'
TOL=1e-5
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p):
 with Path(p).open() as f:return list(csv.DictReader(f))

def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)))

def window_mask(locs,w):return (locs[:,0]>=w[0])&(locs[:,1]>=w[1])&(locs[:,0]<=w[2])&(locs[:,1]<=w[3])
def _normalize_vector(vector):
    arr = np.asarray(vector, dtype=np.float32)
    return arr / (np.linalg.norm(arr) + 1e-9)
normalize=_normalize_vector
def fixed_query_cells(a,w):
 corners=a.hilbert._normalize_coordinates_batch(np.asarray([[w[0],w[1]],[w[2],w[3]]],dtype=a.locs.dtype))>>(16-a.prefix_bits//2)
 lo,hi=corners
 return np.sort(a.prefix_grid[int(lo[1]):int(hi[1])+1,int(lo[0]):int(hi[0])+1].ravel()).tolist()

def grain_analyze(a,w,overlap=True):
 if hasattr(a,'adaptive_budget'):return adaptive_analyze(a,w,overlap)
 ids=a._query_bucket_ids(w);v=np.asarray(ids,dtype=np.int32);cnt=a.hbr.bucket_counts[v];u=int(cnt.sum());chat=0.;lin=0;inner=np.zeros(len(v),dtype=bool)
 if len(v):
  x,y=a.xy_by_prefix[v].T;e=a.grain_edges
  # R_in is conservative under the float32 inclusive predicate.
  corners=a.hilbert._normalize_coordinates_batch(np.asarray([[w[0],w[1]],[w[2],w[3]]],dtype=a.locs.dtype));stride=1<<(16-a.prefix_bits//2);inner=(x*stride>corners[0,0])&((x+1)*stride-1<corners[1,0])&(y*stride>corners[0,1])&((y+1)*stride-1<corners[1,1]);lin=int(cnt[inner].sum())
  if overlap:
   area=np.maximum(0,np.minimum(e[x+1],w[2])-np.maximum(e[x],w[0]))*np.maximum(0,np.minimum(e[y+1],w[3])-np.maximum(e[y],w[1]));chat=float(cnt@(area/((e[x+1]-e[x])*(e[y+1]-e[y]))))
 return dict(chosen_s=a.prefix_bits,ids=ids,U_scan=u,L_in=lin,B=len(ids),C_hat_L=min(u,max(0.,chat)),inner_ids=set(v[inner].tolist()))

def set_grain(original,s):
 a=copy.copy(original)
 if isinstance(s,str):
  a.adaptive_budget=int(s.replace('adaptive',''));a.sorted_key_array=np.sort(a.keys);a.latest_analysis=None;a._execute_location_first=types.MethodType(adaptive_lf,a);return a
 a.prefix_bits=s;counts=np.bincount((a.keys>>(32-s)).astype(np.int32),minlength=1<<s);a.hbr=SimpleNamespace(bucket_counts=counts);a.bucket_starts=np.r_[0,np.cumsum(counts[:-1])].astype(np.int32)
 n=1<<(s//2);stride=1<<(16-s//2);xy=np.array([[x,y] for y in range(n) for x in range(n)],dtype=np.int32);pid=np.array([a.hilbert.xy_to_hilbert(int(x)*stride,int(y)*stride)>>(32-s) for x,y in xy],dtype=np.int32)
 a.prefix_grid=pid.reshape(n,n);a._query_bucket_ids=types.MethodType(fixed_query_cells,a)
 a.xy_by_prefix=np.empty_like(xy);a.xy_by_prefix[pid]=xy;a.grain_edges=np.clip((np.arange(n+1)*stride-.5)/a.hilbert.lon_scale,0,1.00001);a.grain_edges[0]=0
 # Float32 quantization cell bounds conservatively bracket possible anchors.
 a.edge_lo=np.nextafter(a.grain_edges.astype(np.float32),np.float32(-np.inf)).astype(np.float64);a.edge_hi=np.nextafter(a.grain_edges.astype(np.float32),np.float32(np.inf)).astype(np.float64)
 return a
def storage_analyze(a,w,overlap=True):
 an=grain_analyze(a,w,overlap)
 if getattr(a,'is_clustered',False):a.current_analysis=an
 return an

def cluster_lf(self,q,w,k=10,precomputed_bucket_ids=None,return_stats=False):
 from merged_scan import location_first
 an=grain_analyze(self,w) if self.current_analysis is None else self.current_analysis;self.current_analysis=None
 out,stats=location_first(self,q,w,an,k)
 return (out,stats) if return_stats else out

analyze_fast=storage_analyze
def nnls3(x,y):
 best=np.zeros(3);err=float(y@y)
 for bits in itertools.product([False,True],repeat=3):
  active=np.flatnonzero(bits)
  if not len(active):continue
  beta=np.linalg.lstsq(x[:,active],y,rcond=None)[0]
  if np.min(beta)<0:continue
  coef=np.zeros(3);coef[active]=beta;e=float(np.sum((x@coef-y)**2))
  if e<err:best,err=coef,e
 return best

class RevisedProgressive:
 def __init__(self,a,coef):
  self.a=a;self.coef=coef;tab=read(getattr(a,'probe_cost_path',BASE/'P0'/f'{a.dataset}_probe_cost.csv'))
  assert all(int(r.get('N',a.N))==a.N for r in tab)
  self.kp=np.array([int(r['k_prime']) for r in tab]);self.tt=np.array([float(r['T_shape_ms']) for r in tab]);self.backends=[r['best_operator'] for r in tab];self.T_seq=float(np.median([float(r['sequential_ms']) for r in tab]));assert self.kp[-1]==a.N and np.all(np.diff(self.tt)>=0)
 def execute(self,raw,w,method,kstar,k=10):
  a=self.a;t=time.perf_counter_ns();q=normalize(raw);tp=time.perf_counter_ns();an=analyze_fast(a,w);count=an['C_hat_L'];sigma=count/a.N
  kh=kstar if method=='Prog-oracle' else min(a.N,int(np.ceil(k/sigma))) if sigma>0 else a.N
  kh=min(a.N,max(k,int(kh)));a0,asc,ascore=self.coef;upper=float(a0+(asc+ascore)*an['U_scan']);estimate=float(a0+asc*an['U_scan']+ascore*count)
  cap=estimate if method=='Prog-est' or method=='Exact-2way' else upper
  fallback_target='sequential' if self.T_seq<cap else 'location'
  i=min(int(np.searchsorted(self.kp,kh)),len(self.kp)-1);gamma=float(self.tt[i]);planning=(time.perf_counter_ns()-tp)/1e6
  spent=0.;rounds=0;fallback=False;reason='';exact_target='';trace=[];fails=0;start_path='';n=0
  if method=='Exact-2way':
   start_path=fallback_target;exact_target=fallback_target
   if fallback_target=='sequential':ids,n=exact_scan(a,q,w,k);final='sequential'
   else:ids=a._execute_location_first(q,w,k=k,precomputed_bucket_ids=an['ids']);final='location'
  else:
   while gamma<=cap:
    td=time.perf_counter_ns();i=max(int(np.searchsorted(self.tt,gamma,side='right')-1),0);kp=int(self.kp[i]);backend=self.backends[i];planning+=(time.perf_counter_ns()-td)/1e6
    if not start_path:start_path=backend
    tb=time.perf_counter_ns()
    if backend=='sequential':ids,n=exact_scan(a,q,w,k);final='sequential'
    else:
     ids,n=hnsw_probe(a,q,w,kp,k);final='hnsw' if ids is not None else 'hnsw-failed'
    dt=(time.perf_counter_ns()-tb)/1e6;spent+=dt;rounds+=1;trace.append([kp,backend,dt,n])
    if ids is None:
     fails+=1;fallback=True;reason='hnsw_failure';exact_target='sequential';ids,n=exact_scan(a,q,w,k);final='sequential-fallback';break
    if backend=='sequential' or n>=k or kp==a.N:break
    td=time.perf_counter_ns();gamma*=2;planning+=(time.perf_counter_ns()-td)/1e6
   else:
    fallback=True;reason='budget';exact_target=fallback_target
    if not start_path:start_path=fallback_target
    if fallback_target=='sequential':ids,n=exact_scan(a,q,w,k);final='sequential-fallback'
    else:ids=a._execute_location_first(q,w,k=k,precomputed_bucket_ids=an['ids']);final='location-fallback'
  latency=(time.perf_counter_ns()-t)/1e6
  return ids,dict(latency_ms=latency,planning_ms=planning,execution_ms=latency-planning,U_scan=an['U_scan'],L_in=an['L_in'],C_hat_L=count,B=an['B'],k_hat=kh,k_star=kstar,probe_rounds=rounds,fallback=fallback,final_path=final,start_path=start_path,probe_ms=spent,wasted_probe_ms=spent if fallback else 0.,T_loc_bar=upper,T_loc_est=estimate,routing_cost=cap,probe_trace=json.dumps(trace),T_seq=self.T_seq,hnsw_failures=fails,fallback_reason=reason,exact_fallback=exact_target)
def unique_index(a,case,M=32,ef_construction=200):
 folder=DEDUP/'indexes'/case/str(a.N)
 if (M,ef_construction)!=(32,200):folder=folder/f'M{M}_efc{ef_construction}'
 folder.mkdir(parents=True,exist_ok=True)
 path=folder/'unique.npz'
 if path.exists():
  z=np.load(path);first=z['first'];inverse=z['inverse'];vectors=a.shapes[first]
 else:
  _,first,inv=np.unique(a.shapes,axis=0,return_index=True,return_inverse=True)
  order=np.argsort(first);mapping=np.empty(len(first),dtype=np.int32);mapping[order]=np.arange(len(first));first=first[order];inverse=mapping[inv]
  vectors=np.ascontiguousarray(a.shapes[first]);np.savez_compressed(path,first=first,inverse=inverse)
 graphfile=folder/'distinct_shape_hnsw.bin';meta=folder/'index.json'
 graph=hnswlib.Index(space='ip',dim=a.shapes.shape[1])
 if graphfile.exists():
  provenance=json.loads(meta.read_text());assert provenance['sha256']==sha(graphfile)
  graph.load_index(str(graphfile))
 else:
  start=time.perf_counter();graph.init_index(max_elements=len(vectors),M=M,ef_construction=ef_construction,random_seed=100);graph.set_num_threads(1)
  graph.add_items(vectors,np.arange(len(vectors)),num_threads=1);temp=graphfile.with_suffix('.building.bin');graph.save_index(str(temp));temp.replace(graphfile)
  provenance=dict(N=a.N,distinct_vectors=len(vectors),build_seconds=time.perf_counter()-start,index_bytes=graphfile.stat().st_size,sha256=sha(graphfile),parameters=dict(M=M,ef_construction=ef_construction,random_seed=100,threads=1,space='ip',insertion_order='first original row occurrence, ascending'),frozen_index_modified=False,unique_definition='exact float32 row equality',vector_values_changed=False)
  dump(meta,provenance)
 graph.set_num_threads(1);assert graph.get_current_count()==len(vectors)
 sample=np.linspace(0,len(vectors)-1,min(128,len(vectors)),dtype=int);assert np.array_equal(graph.get_items(sample),vectors[sample])
 return graph,vectors,first,inverse,folder

class PostingsProbe:
 def __init__(self,a,graph,inverse):
  self.a=a;self.graph=graph;self.to_rows=np.arange(a.N,dtype=np.int32) if getattr(a,'is_clustered',False) else a.h_ids_np
  original_rows=a.perm if getattr(a,'is_clustered',False) else a.h_ids_np
  self.labels=inverse[original_rows];self.order=np.argsort(self.labels,kind='stable').astype(np.int32)
  counts=np.bincount(self.labels,minlength=graph.get_current_count());self.offsets=np.r_[0,np.cumsum(counts)];self.limit=len(counts)
 def execute(self,q,w,kp,beta,k):
  a=self.a;kp=min(self.limit,int(kp));self.graph.set_ef(max(getattr(a,'probe_ef_min',200),kp,int(beta*kp)))
  try:labels,_=self.graph.knn_query(q.reshape(1,-1),k=kp,num_threads=1)
  except RuntimeError as exc:
   if 'Cannot return the results in a contiguous 2D array' not in str(exc):raise
   return None,0
  labels=labels[0]
  if len(labels)!=kp:return None,0
  cached=getattr(a,'dedup_context',None)
  an=cached[1] if cached is not None and np.array_equal(cached[0],w) and 'inner_ids' in cached[1] else storage_analyze(a,w)
  # Each posting is ascending clustered position. Intersections use binary search.
  from merged_scan import ranges as merged_ranges
  rr,boundary,_,_=merged_ranges(a,an)
  # Singleton lists dominate rare shapes. Test their positions against merged
  # scan ranges together, then skip nonmatching labels without a Python binary
  # search per label. Multi-object lists keep the specified binary intersection.
  lengths=self.offsets[labels+1]-self.offsets[labels];single=lengths==1;valid_single=np.zeros(len(labels),dtype=bool);single_positions=np.full(len(labels),-1,dtype=np.int32)
  where=np.flatnonzero(single)
  if len(where) and len(rr):
   hp=self.order[self.offsets[labels[where]]];single_positions[where]=hp;which=np.searchsorted(rr[:,0],hp,side='right')-1;inside=(which>=0)&(hp<rr[np.maximum(which,0),1]);candidate=where[inside]
   if len(candidate) and len(boundary):
    pp=single_positions[candidate];bb=np.searchsorted(boundary[:,0],pp,side='right')-1;edge=(bb>=0)&(pp<boundary[np.maximum(bb,0),1]);inside2=np.ones(len(candidate),dtype=bool);inside2[edge]=window_mask(a.locs[self.to_rows[pp[edge]]],w);candidate=candidate[inside2]
   valid_single[candidate]=True
  active=np.flatnonzero((~single)|valid_single)
  positions=[];scores=[];count=0
  for label_pos in active:
   j=labels[label_pos]
   if single[label_pos]:
    p=self.to_rows[single_positions[label_pos:label_pos+1]];count+=1;positions.append(p);scores.append(np.full(1,np.dot(a.shapes[p[0]],q),dtype=np.float32))
    if count>=k:break
    continue
   posting=self.order[self.offsets[j]:self.offsets[j+1]];matches=[]
   for lo,hi in rr:
    l,r=np.searchsorted(posting,[lo,hi]);p=self.to_rows[posting[l:r]]
    if len(p) and len(boundary):
     hilbert_positions=posting[l:r];jbound=np.searchsorted(boundary[:,0],hilbert_positions,side='right')-1;on_boundary=(jbound>=0)&(hilbert_positions<boundary[np.maximum(jbound,0),1])
     valid=np.ones(len(p),dtype=bool);valid[on_boundary]=window_mask(a.locs[p[on_boundary]],w);p=p[valid]
    if len(p):matches.append(p)
   if matches:
    p=np.concatenate(matches);count+=len(p);positions.append(p);score=np.dot(a.shapes[p[0]],q);scores.append(np.full(len(p),score,dtype=np.float32))
   if count>=k:break
  ids=np.concatenate(positions) if positions else np.empty(0,dtype=np.int32);sc=np.concatenate(scores) if scores else np.empty(0,dtype=np.float32)
  ids,_=partial_topk(ids,sc,k,getattr(a,'perm',None));return ids.tolist(),count
def new_location_first(a,q,w,k=10,precomputed_bucket_ids=None,return_stats=False):
 if getattr(a,'is_clustered',False) or hasattr(a,'query_candidates') or hasattr(a,'adaptive_budget'):
  return a._execute_location_first(q,w,k=k,precomputed_bucket_ids=precomputed_bucket_ids,return_stats=return_stats)
 return _partial_unclustered(a,q,w,k=k,precomputed_bucket_ids=precomputed_bucket_ids,return_stats=return_stats)

def path_name(s):
 if 'hnsw' in s:return 'hnsw'
 if s in ('location','location-fallback','location_first'):return 'location_first'
 return 'vector_scan'

def probe(a,q,w,kp,beta=1,k=10):
 if hasattr(a,'dedup_operator'):return a.dedup_operator.execute(q,w,kp,beta,k)
 a.shape_index.set_ef(max(int(beta*kp),getattr(a,'probe_ef_min',200)))
 try:_,labels=a.shape_index.raw_search(q.reshape(1,-1),min(int(kp),a.N))
 except RuntimeError as exc:
  if 'Cannot return the results in a contiguous 2D array' not in str(exc):raise
  return None,0
 ids=labels[0];ids=ids[(ids>=0)&(ids<a.N)]
 if len(ids)!=min(int(kp),a.N):return None,0
 v=ids[window_mask(a.locs[ids],w)];return v[:k].tolist(),len(v)

class Engine(RevisedProgressive):
 def __init__(self,a,coef,table=None,beta=1,stable=False,analysis=analyze_fast,tree_unit=None):
  a.probe_cost_path=table or getattr(a,'probe_cost_path',BASE/'P0'/f'{a.dataset}_probe_cost.csv')
  if hasattr(a,'dedup_operator'):
   self.a=a;self.coef=np.asarray(coef);tab=read(a.probe_cost_path)
   assert all(int(r.get('N',a.N))==a.N for r in tab)
   self.kp=np.array([int(r['k_prime']) for r in tab]);self.tt=np.array([float(r['T_shape_ms']) for r in tab]);self.backends=[r['best_operator'] for r in tab];self.T_seq=float(np.median([float(r['sequential_ms']) for r in tab]));assert self.kp[-1]==a.probe_budget_limit and np.all(np.diff(self.tt)>=0)
  else:super().__init__(a,np.asarray(coef))
  self.beta=beta;self.stable=stable;self.analysis=analysis;self.tree_unit=tree_unit
 def execute(self,raw,w,method,kstar,k=10):
  a=self.a;t=time.perf_counter_ns();q=normalize(raw);tp=time.perf_counter_ns();an=self.analysis(a,w);count=an['C_hat_L'];sigma=count/a.N
  kh=kstar if method=='Prog-oracle' else k if method=='Prog-k' else min(a.N,int(np.ceil(k/sigma))) if sigma>0 else a.N
  limit=getattr(a,'probe_budget_limit',a.N);kh=min(limit,max(k,int(kh)));a0,asc,ascore=self.coef
  if hasattr(a,'dedup_operator'):a.dedup_context=(np.asarray(w).copy(),an)
  if self.tree_unit is not None:upper=estimate=float(self.tree_unit*count)
  else:upper=float(a0+(asc+ascore)*an['U_scan']);estimate=float(a0+asc*an['U_scan']+ascore*count)
  cap=upper if method in ('Prog-overlap','Prog-oracle') else estimate
  if method=='Prog-nofallback':cap=float('inf')
  fallback_target='vector_scan' if self.T_seq<cap else 'location_first'
  i=min(int(np.searchsorted(self.kp,kh)),len(self.kp)-1);gamma=float(self.tt[i]);planning=(time.perf_counter_ns()-tp)/1e6
  spent=0.;rounds=0;fallback=False;reason='';exact_target='';trace=[];fails=0;start_path='';n=0;previous=None;exact=False
  def finish_exact(target):
   if target=='vector_scan':return exact_scan(a,q,w,k)[0]
   return new_location_first(a,q,w,k=k,precomputed_bucket_ids=an['ids'])
  if method=='Exact-2way':ids=finish_exact(fallback_target);final=fallback_target;start_path=final;exact=True
  else:
   while gamma<=cap:
    td=time.perf_counter_ns();i=max(int(np.searchsorted(self.tt,gamma,side='right')-1),0);kp=int(self.kp[i]);backend=self.backends[i];planning+=(time.perf_counter_ns()-td)/1e6
    if not start_path:start_path=path_name(backend)
    tb=time.perf_counter_ns()
    if backend=='sequential':ids,n=exact_scan(a,q,w,k);final='vector_scan';exact=True
    else:ids,n=probe(a,q,w,kp,self.beta,k);final='hnsw'
    dt=(time.perf_counter_ns()-tb)/1e6;spent+=dt;rounds+=1;trace.append([kp,path_name(backend),dt,n])
    if ids is None:
     fails+=1;fallback=True;reason='hnsw_failure';exact_target='vector_scan';ids=finish_exact(exact_target);final='vector_scan';exact=True;break
    if backend=='sequential':break
    enough=n>=k or kp==limit
    if enough and not self.stable:break
    if enough and self.stable:
     current=np.sort(a.shapes[ids].astype(np.float64)@q.astype(np.float64))[::-1]
     if previous is not None and len(current)==len(previous) and np.all(np.abs(current-previous)<=TOL):break
     previous=current
    else:previous=None
    td=time.perf_counter_ns();gamma*=getattr(a,'budget_growth_factor',2);planning+=(time.perf_counter_ns()-td)/1e6
   else:
    fallback=True;reason='budget';exact_target=fallback_target
    if not start_path:start_path=fallback_target
    ids=finish_exact(fallback_target);final=fallback_target;exact=True
  latency=(time.perf_counter_ns()-t)/1e6
  return ids,dict(latency_ms=latency,planning_ms=planning,execution_ms=latency-planning,U_scan=an['U_scan'],L_in=an['L_in'],C_hat_L=count,B=an['B'],k_hat=kh,k_star=kstar,probe_rounds=rounds,fallback=fallback,final_path=final,start_path=start_path,probe_ms=spent,wasted_probe_ms=spent if fallback else 0.,T_loc_bar=upper,T_loc_est=estimate,routing_cost=cap,probe_trace=json.dumps(trace),T_seq=self.T_seq,hnsw_failures=fails,fallback_reason=reason,exact_fallback=exact_target,exact=exact)
class DirectSingletonProbe(PostingsProbe):
 """Singleton shapes use one direct window test; other postings are unchanged."""

_source=textwrap.dedent(inspect.getsource(PostingsProbe.execute))
_begin=_source.index(" cached=getattr(a,'dedup_context',None)")
_end=_source.index(' active=np.flatnonzero',_begin)
_direct=""" lengths=self.offsets[labels+1]-self.offsets[labels];single=lengths==1
 valid_single=np.zeros(len(labels),dtype=bool);single_positions=np.full(len(labels),-1,dtype=np.int32)
 where=np.flatnonzero(single)
 if len(where):
  hp=self.order[self.offsets[labels[where]]];single_positions[where]=hp
  valid_single[where]=window_mask(a.locs[self.to_rows[hp]],w)
 if np.any(~single):
  cached=getattr(a,'dedup_context',None)
  an=cached[1] if cached is not None and np.array_equal(cached[0],w) and 'inner_ids' in cached[1] else storage_analyze(a,w)
  from merged_scan import ranges as merged_ranges
  rr,boundary,_,_=merged_ranges(a,an)
 else:
  rr=boundary=np.empty((0,2),dtype=np.int32)
"""
_ns=dict(PostingsProbe.execute.__globals__)
exec(compile(_source[:_begin]+_direct+_source[_end:],'optimization13_direct_singletons','exec'),_ns)
DirectSingletonProbe.execute=_ns['execute']

