import time
from runtime import normalize as _normalize_vector
TOP_K=10
def run_inference(): pass
class ShapeWidenMixin:
    def shape_widen_baseline(self, query_shape, query_loc_rect, k=TOP_K, probe_budgets=(200, 500, 1000), return_meta: bool = False):
        """Post-filtered ANN baseline with deployable adaptive widening.

        The baseline widens the Shape-First probe only until the spatial
        post-filter has enough survivors for top-k, or until the final cap is
        reached. It does not inspect Static-Loc results or any quality oracle.
        """
        start = time.time()
        run_inference()
        q_norm = _normalize_vector(query_shape)
        budgets = [int(b) for b in probe_budgets if int(b) > 0]
        if not budgets:
            budgets = [int(k)]
        budgets = sorted(dict.fromkeys(budgets))
        final_results = []
        final_stats = {"shape_probe_count": 0, "filtered_count": 0}
        total_probe_count = 0
        tried = []
        for budget in budgets:
            res_ids, exec_stats = self._execute_shape_first(q_norm, query_loc_rect, budget, k=k, return_stats=True)
            final_results = res_ids
            final_stats = exec_stats
            total_probe_count += int(exec_stats.get("shape_probe_count", 0))
            tried.append(int(budget))
            if int(exec_stats.get("filtered_count", 0)) >= int(k):
                break
        latency = time.time() - start
        if return_meta:
            meta = {
                "probe_budgets": ",".join(str(b) for b in tried),
                "final_probe_budget": int(tried[-1]) if tried else 0,
                "rounds": int(len(tried)),
                "total_shape_probe_count": int(total_probe_count),
                "shape_probe_count": int(final_stats.get("shape_probe_count", 0)),
                "filtered_candidate_count": int(final_stats.get("filtered_count", 0)),
                "shape_exec_method": final_stats.get("shape_exec_method", "hnsw"),
            }
            return latency, final_results, meta
        return latency, final_results
