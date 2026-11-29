"""Full-pool retrieval metrics, with explicit identity and tie conventions."""
import hashlib
import numpy as np


def order(scores, keys, query_id, seed=0):
    """Descending scores, then seeded structure hashes: invariant to row permutations."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or len(scores) != len(keys) or not np.isfinite(scores).all():
        raise ValueError("Scores must be finite and aligned with candidates")
    ties = [hashlib.sha256(f"{seed}\0{query_id}\0{k}".encode()).hexdigest() for k in keys]
    return np.lexsort((np.asarray(ties), -scores))


def evaluate(data, scores, seed=0):
    scores = np.asarray(scores)
    if scores.shape != (len(data.X),): raise ValueError("One score is required per candidate")
    ranks, present, records = [], [], []
    for i, (a, b) in enumerate(data.groups()):
        if not data.reference_keys[i]: raise ValueError("Evaluation requires reference keys")
        ordered = order(scores[a:b], data.candidate_keys[a:b], data.query_ids[i], seed)
        positions = np.flatnonzero(data.candidate_keys[a:b][ordered] == data.reference_keys[i])
        found = bool(len(positions))
        rank = int(positions[0]) + 1 if found else None
        ranks.append(rank if found else np.inf)
        present.append(found)
        records.append({"query_id": str(data.query_ids[i]), "reference_present": found,
                        "rank": rank, "top1_key": str(data.candidate_keys[a:b][ordered[0]]),
                        "n_candidates": int(b - a)})
    r, mask = np.asarray(ranks), np.asarray(present)
    def summary(values):
        if not len(values): return None
        return {**{f"hit@{k}": float((values <= k).mean() * 100) for k in [1, 5, 10, 20]},
                "mrr_percent": float((1 / values).mean() * 100)}
    return {"n_queries": len(r), "n_reference_present": int(mask.sum()),
            "reference_coverage_percent": float(mask.mean() * 100),
            "all_queries": summary(r), "reference_present_queries": summary(r[mask]),
            "tie_policy": "score descending, seeded SHA256 of query and structure key",
            "tie_seed": seed, "identity": "supplied candidate/reference keys; exporter uses first InChIKey block",
            "per_query": records}


def fuse(data, method, seed=0, rrf_k=60, normalization_data=None):
    if method not in {"zmean", "global_zmean", "rankproduct", "rrf", "borda"}: raise ValueError("Unknown fusion method")
    if rrf_k <= 0: raise ValueError("RRF k must be positive")
    if method == "global_zmean":
        if normalization_data is None:
            raise ValueError("Global z-mean requires separate normalization data")
        reference = normalization_data.select_features(data.feature_names.tolist()).X
        counts = np.isfinite(reference).sum(axis=0)
        mean = np.nansum(reference, axis=0) / np.maximum(counts, 1)
        variance = np.nansum((reference - mean) ** 2, axis=0) / np.maximum(counts, 1)
        scale = np.sqrt(variance)
        standardized = np.divide(data.X - mean, scale, out=np.zeros_like(data.X, dtype=float), where=scale > 0)
        finite = np.isfinite(data.X) & (counts > 0)
        return np.where(finite, standardized, 0).sum(axis=1) / np.maximum(finite.sum(axis=1), 1)
    result = np.zeros(len(data.X))
    for qi, (a, b) in enumerate(data.groups()):
        x = data.X[a:b].astype(float)
        sums, count = np.zeros(b - a), np.zeros(b - a)
        for col in x.T:
            finite = np.isfinite(col)
            if not finite.any(): continue
            indices = np.flatnonzero(finite)
            values = col[finite]
            if method == "zmean":
                sums[finite] += (values - values.mean()) / max(values.std(), 1e-8)
                count[finite] += 1
            else:
                permutation = np.argsort(-values, kind="stable")
                ordered = indices[permutation]
                sorted_values = values[permutation]
                starts = np.r_[0, 1 + np.flatnonzero(sorted_values[1:] != sorted_values[:-1])]
                ends = np.r_[starts[1:], len(sorted_values)]
                rank = np.repeat((starts + 1 + ends) / 2, ends - starts)
                if method == "rankproduct":
                    sums[ordered] -= np.log(rank)
                    count[ordered] += 1
                else:
                    sums[ordered] += 1 / (rrf_k + rank) if method == "rrf" else len(ordered) - rank
        result[a:b] = sums / np.maximum(count, 1) if method in {"zmean", "rankproduct"} else sums
    return result
