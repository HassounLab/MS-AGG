#!/usr/bin/env python3
"""Summarize retained formula predictions, fixed fusion, and paired uncertainty.

No models are fitted here. Bootstrap units are queries or reference-molecule
clusters; both estimate the spectrum-weighted mean across the four fixed seeds.
Permutation tests flip each reference-molecule cluster as a unit.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from reproduction.common import digest, load, metrics, write


def paired(a, b, keys, seed=20260917, boot=2000, permutations=10000):
    d = np.asarray(a, float) - np.asarray(b, float)
    _, inv = np.unique(keys, return_inverse=True)
    counts = np.bincount(inv)
    sums = np.bincount(inv, weights=d)
    rng = np.random.default_rng(seed)
    query, cluster = [], []
    for _ in range(boot):
        query.append(d[rng.integers(len(d), size=len(d))].mean())
        sample = rng.integers(len(counts), size=len(counts))
        cluster.append(sums[sample].sum() / counts[sample].sum())
    exceed = 0
    observed = abs(sums.sum())
    for _ in range(permutations):
        signs = rng.integers(0, 2, size=len(counts)) * 2 - 1
        exceed += abs(np.dot(signs, sums)) >= observed - 1e-12
    return {
        "difference_pp": float(d.mean() * 100),
        "query_ci95_pp": (np.quantile(query, [0.025, 0.975]) * 100).tolist(),
        "molecule_ci95_pp": (np.quantile(cluster, [0.025, 0.975]) * 100).tolist(),
        "molecule_signflip_p": (exceed + 1) / (permutations + 1),
        "exceedances": int(exceed),
        "permutations": permutations,
        "bootstrap_resamples": boot,
        "seed": seed,
        "molecules": len(counts),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "script_sha256": digest(__file__),
        "runs": {},
        "summaries": {},
        "baselines": {},
        "comparisons": {},
        "sd_ddof": 1,
    }
    correct = {}
    query_ids = keys = None
    groups = {}
    for f in sorted((args.root / "formula_runs").glob("*/*/*/seed_*/complete.json")):
        meta = json.loads(f.read_text())
        for name, checksum in meta["artifact_hashes"].items():
            assert digest(f.parent / name) == checksum, (f, name)
        z = load(f.parent / "predictions.npz")
        if query_ids is None:
            query_ids, keys = z["query_ids"], z["reference_keys"]
        assert np.array_equal(query_ids, z["query_ids"])
        assert np.array_equal(keys, z["reference_keys"])
        rank = z["rank_2d"]
        m = {
            **{f"h{k}": float(np.mean(rank <= k) * 100) for k in [1, 5, 10, 20]},
            "mrr": float(np.mean(1 / rank) * 100),
        }
        assert all(abs(m[k] - meta["metrics"]["connectivity_2d"][k]) < 1e-10 for k in m)
        group = str(f.parent.parent.relative_to(args.root / "formula_runs"))
        run = group + "/" + f.parent.name
        report["runs"][run] = {
            "metrics": m,
            "complete_sha256": digest(f),
            "canonical_and_2d_ranks_identical": bool(
                np.array_equal(rank, z["rank_canonical"])
            ),
        }
        groups.setdefault(group, []).append(m)
        correct.setdefault(group, []).append(rank == 1)
    for group, rows in groups.items():
        assert len(rows) == 4, (group, len(rows))
        report["summaries"][group] = {
            k: {
                "mean": float(np.mean([v[k] for v in rows])),
                "sd": float(np.std([v[k] for v in rows], ddof=1)),
            }
            for k in rows[0]
        }
        correct[group] = np.mean(correct[group], axis=0)
    manifest = json.loads((args.root / "formula/input_manifest.json").read_text())
    for split in ["val", "test"]:
        assert (
            digest(args.root / "formula" / f"{split}.npz")
            == manifest["datasets"][split]["sha256"]
        )
    val = load(args.root / "formula/val.npz")
    test = load(args.root / "formula/test.npz")
    assert np.array_equal(test["query_ids"], query_ids)
    names = list(test["feature_names"])
    externals = ["s_flare", "s_iceberg", "s_jestr"]
    subsets = {
        "full": list(range(len(names))),
        "external": [names.index(n) for n in externals],
        "internal": [i for i, n in enumerate(names) if n not in externals],
    }
    mu = np.mean(val["X"].astype(float), axis=0)
    sd = np.std(val["X"].astype(float), axis=0)
    sd[sd == 0] = 1
    baseline_scores = {n: test["X"][:, names.index(n)].astype(float) for n in externals}
    for subset, columns in subsets.items():
        X = test["X"][:, columns]
        # Legacy formula fusion uses fitting-set column statistics; distinguish it
        # from the within-query normalization used by other pool settings.
        baseline_scores["global_zmean_" + subset] = (
            (X - mu[columns]) / sd[columns]
        ).mean(1)
        local = np.empty(len(X), float)
        for a, b in zip(test["offsets"][:-1], test["offsets"][1:]):
            x = X[a:b].astype(float)
            local[a:b] = ((x - x.mean(0)) / (x.std(0) + 1e-8)).mean(1)
        baseline_scores["within_pool_zmean_" + subset] = local
    for name, scores in baseline_scores.items():
        m, predictions = metrics(test, scores)
        np.savez_compressed(args.output / f"baseline_{name}.npz", **predictions)
        report["baselines"][name] = m
        correct[name] = predictions["rank_2d"] == 1
    comparisons = [
        ("headline/full/lambdamart", "headline/full/mlp"),
        ("headline/full/lambdamart", "headline/full/yetirank"),
        ("headline/full/yetirank", "headline/full/mlp"),
        ("headline/full/lambdamart", "s_iceberg"),
        ("headline/full/lambdamart", "global_zmean_full"),
        ("headline/full/lambdamart", "within_pool_zmean_full"),
        ("ablation200/full/lambdamart", "ablation200/external/lambdamart"),
        ("ablation200/full/lambdamart", "ablation200/internal/lambdamart"),
        ("ablation200/internal/lambdamart", "global_zmean_internal"),
        ("ablation200/internal/lambdamart", "within_pool_zmean_internal"),
    ]
    for a, b in comparisons:
        name = a + " minus " + b
        report["comparisons"][name] = paired(correct[a], correct[b], keys)
        print(name, report["comparisons"][name], flush=True)
    report["baseline_prediction_hashes"] = {
        f.name: digest(f) for f in args.output.glob("*.npz")
    }
    report["input_manifest_sha256"] = digest(args.root / "formula/input_manifest.json")
    write(args.output / "analysis.json", report)


if __name__ == "__main__":
    main()
