"""Exact partial selection; same descending (float32 score, original row ID) order."""
import numpy as np
import time

def partial_topk(ids,scores,k,tie_keys=None,profile=None):
 ids=np.asarray(ids,dtype=np.int32);scores=np.asarray(scores);k=min(max(int(k),0),len(ids))
 if k==0:return np.empty(0,dtype=np.int32),np.empty(0,dtype=scores.dtype)
 t=time.perf_counter_ns() if profile is not None else 0
 if len(ids)>k:
  cutoff=np.partition(scores,len(scores)-k)[len(scores)-k]
  strong=np.flatnonzero(scores>cutoff);need=k-len(strong)
  if profile is not None:profile['threshold_ns']=time.perf_counter_ns()-t;t=time.perf_counter_ns()
  ties=np.flatnonzero(scores==cutoff) if need else np.empty(0,dtype=np.int32)
  if profile is not None:profile['threshold_ties']=len(ties);profile['ties_needed']=need
  if len(ties)>need and need:
   # Fetch original row priorities only for ties, never for all spatial matches.
   p=ids[ties] if tie_keys is None else np.asarray(tie_keys)[ids[ties]]
   ties=ties[np.argpartition(p,len(ties)-need)[-need:]]
  take=np.concatenate([strong,ties]);ids=ids[take];scores=scores[take]
  if profile is not None:profile['ties_ns']=time.perf_counter_ns()-t;t=time.perf_counter_ns()
 elif profile is not None:profile.update(threshold_ns=0,ties_ns=0,threshold_ties=0,ties_needed=0)
 priority=ids if tie_keys is None else np.asarray(tie_keys)[ids]
 order=np.lexsort((-priority.astype(np.int64),-scores))
 if profile is not None:profile['final_sort_ns']=time.perf_counter_ns()-t
 return ids[order],scores[order]
