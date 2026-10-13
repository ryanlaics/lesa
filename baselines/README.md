# Baselines

Run/import these modules from the package root.

- tree_refine.py: repaired RTree-Refine, KDTree-Refine, Quadtree-Refine operators.
  Trees takes an object with locs, shapes and N. execute(name, vector, window)
  returns IDs and timing metadata; the extracted experiment operator uses k=10.
  R-tree uses incremental point insertion and intersection_v, as in the window
  scan comparison. Vectors remain in their original row order.
- fused_joint.py: original Fused-Joint implementation and its direct helpers.
  FusedJointBaseline(ids, shapes, locs, probe_budget=1000); execute(shape, center,
  window, k=10). The experiment's encoded-target hook is a no-op.
- shape_widen.py: original Shape-Widen method, packaged as a mixin. Attach it to
  an object that provides _execute_shape_first(..., return_stats=True). It retains
  the original 200/500/1000 default probe budgets; use the saved validation setup.
- PostFilter-Iter: runtime.Engine with method='Prog-nofallback', using the
  object-level index and its own calibrated cost table. postfilter_protocol.txt
  preserves its campaign registration. Do not use the distinct-vector LESA index
  as the PostFilter-Iter baseline.
- VectorScan and the fixed LESA plans remain in merged_scan.py/runtime.py.
- acorn/: repaired native source, bridge, adapter, patch and build requirements.

These are operators and source references. The five-round paper campaign requires
its original datasets, saved indexes, calibration and validation settings; those
large artifacts and the historical scheduler are not included.
