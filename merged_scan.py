"""Contiguous Hilbert scans. Legacy operators and frozen vectors are untouched."""
import numpy as np
import time
from partial_topk import partial_topk
VERSION='merged_ranges_v3_no_recompute'

def mask(locs,w):
 return (locs[:,0]>=w[0])&(locs[:,1]>=w[1])&(locs[:,0]<=w[2])&(locs[:,1]<=w[3])

def ranges(a,an):
 ids=np.asarray(an['ids'],dtype=np.int32)
 if an.get('ranges') is not None:
  rr=np.asarray(an['ranges'],dtype=np.int64).reshape(-1,2);lo,hi=rr.T
 else:
  lo=a.bucket_starts[ids].astype(np.int64);hi=lo+a.hbr.bucket_counts[ids]
 good=hi>lo;lo,hi,ids=lo[good],hi[good],ids[good]
 inside=np.isin(ids,np.fromiter(an['inner_ids'],dtype=np.int32))
 def merge(l,h):
  if not len(l):return np.empty((0,2),dtype=np.int64)
  start=np.r_[True,l[1:]!=h[:-1]];stop=np.r_[start[1:],True]
  return np.column_stack([l[start],h[stop]])
 return merge(lo,hi),merge(lo[~inside],hi[~inside]),int(len(lo)),int(np.sum(inside))

def location_first(a,q,w,an,k=10,profile=False):
 parts={};start=time.perf_counter_ns();rr,boundary,nranges,ninner=ranges(a,an)
 parts['range_enumeration_ns']=time.perf_counter_ns()-start
 parts.update(raw_ranges=nranges,merged_ranges=len(rr),boundary_ranges=len(boundary),interior_prefix_cells=ninner)
 t=time.perf_counter_ns();lengths=rr[:,1]-rr[:,0] if len(rr) else np.empty(0,dtype=np.int64);offsets=np.r_[0,np.cumsum(lengths)];total=int(offsets[-1])
 scores=np.empty(total,dtype=np.float32);positions=np.empty(total,dtype=np.int32)
 for j,(lo,hi) in enumerate(rr):positions[offsets[j]:offsets[j+1]]=np.arange(lo,hi,dtype=np.int32)
 parts['slice_copy_ns']=time.perf_counter_ns()-t
 t=time.perf_counter_ns()
 for j,(lo,hi) in enumerate(rr):np.dot(a.shapes[lo:hi],q,out=scores[offsets[j]:offsets[j+1]])
 parts['scoring_ns']=time.perf_counter_ns()-t
 # Only boundary positions receive window tests. Internal spans are never tested.
 t=time.perf_counter_ns();matched=total
 if len(boundary):
  parents=np.searchsorted(rr[:,0],boundary[:,0],side='right')-1
  for (lo,hi),j in zip(boundary,parents):
   valid=mask(a.locs[lo:hi],w);matched-=int(len(valid)-np.count_nonzero(valid));b=int(offsets[j]+lo-rr[j,0]);scores[b:b+hi-lo][~valid]=-np.inf
 parts['window_test_ns']=time.perf_counter_ns()-t
 parts['score_compatibility_ns']=0;parts['compatibility_prefix_cells']=0;parts['compatibility_objects']=0
 t=time.perf_counter_ns();chosen,_=partial_topk(positions,scores,min(k,matched),a.perm,parts if profile else None);out=chosen.tolist();parts['topk_ns']=time.perf_counter_ns()-t
 parts.update(total_ns=time.perf_counter_ns()-start,scanned=total,matched=matched)
 a.scan_profile=parts
 # Preserve the historical component interface used by the P3 runner.
 a.components_ns=(parts['range_enumeration_ns']+parts['window_test_ns'],parts['slice_copy_ns'],parts['scoring_ns'],parts['topk_ns'])
 return out,dict(prefilter_candidates=total,postfilter_candidates=matched)

def vector_scan(a,q,w,k=10,profile=False):
 start=time.perf_counter_ns();t=start;scores=np.dot(a.shapes,q);parts=dict(scoring_ns=time.perf_counter_ns()-t,range_enumeration_ns=0,raw_ranges=1,merged_ranges=1,boundary_ranges=1)
 t=time.perf_counter_ns();ids=np.flatnonzero(mask(a.locs,w)).astype(np.int32);count=len(ids);parts['window_test_ns']=time.perf_counter_ns()-t
 t=time.perf_counter_ns();local=scores[ids];parts['slice_copy_ns']=time.perf_counter_ns()-t
 t=time.perf_counter_ns();chosen,_=partial_topk(ids,local,min(k,count),getattr(a,'perm',None),parts if profile else None);out=chosen.tolist();parts['topk_ns']=time.perf_counter_ns()-t
 parts.update(total_ns=time.perf_counter_ns()-start,scanned=a.N,matched=count);a.scan_profile=parts
 return out,count
