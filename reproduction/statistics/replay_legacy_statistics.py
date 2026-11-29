#!/usr/bin/env python3
"""Retain a replay of the recovered mass/decoy statistical-fit protocol.

This is the separate 200-round statistical analysis, not the primary fits.
Feature order, tie seeds, and bootstrap/permutation RNG consumption follow
the recovered 12 September sources. Models, scores and null draws are saved.
"""

import argparse
import importlib.metadata
import json
from pathlib import Path
import time
import numpy as np
import lightgbm as lgb
from reproduction.common import digest, write

SEEDS = [0, 1, 42, 2024]
INTERNAL = [
    "s_r3",
    "s_r2",
    "s_av",
    "s_ap",
    "pn_msn",
    "pn_msn_spec",
    "s_anchor_max",
    "s_anchor_posw",
    "nn_max_K10",
    "nn_max_K30",
    "nn_max_K100",
    "nn_mean_K100",
    "joint_spec_max",
    "joint_mol_max",
    "joint_mol_wmean",
    "joint_mol_top3",
]
FEATURES = INTERNAL + ["s_iceberg", "s_jestr", "s_flare"]


def read(path):
    m = json.loads((path / "manifest.json").read_text())
    assert digest(path / "features.npz") == m["features_sha256"]
    with np.load(path / "features.npz", allow_pickle=False) as z:
        names = list(z["feature_names"])
        result = {
            k: z[k]
            for k in [
                "labels_canonical",
                "offsets",
                "original_query_ids",
                "reference_keys",
                "candidate_keys",
            ]
        }
        result["X"] = z["X"][:, [names.index(f) for f in FEATURES]]
    assert np.isfinite(result["X"]).all()
    return result


def correctness(scores, data):
    result = []
    for i, (a, b) in enumerate(zip(data["offsets"][:-1], data["offsets"][1:])):
        qi = int(data["original_query_ids"][i])
        jitter = np.random.default_rng(int(str(abs(hash(qi)))[:9])).random(b - a) * 1e-9
        j = a + int(np.argmax(scores[a:b].astype(np.float64) + jitter))
        result.append(data["candidate_keys"][j] == data["reference_keys"][i])
    return np.asarray(result, dtype=float)


def query_stats(a, b, rng):
    diff = a - b
    n = len(diff)
    boots = np.array([100 * diff[rng.integers(0, n, n)].mean() for _ in range(1000)])
    null = np.empty(10000)
    for i in range(10000):
        signs = rng.integers(0, 2, n) * 2 - 1
        null[i] = (signs * diff).mean()
    count = int((np.abs(null) >= abs(diff.mean())).sum())
    return (
        {
            "difference_pp": float(100 * diff.mean()),
            "ci95_pp": np.percentile(boots, [2.5, 97.5]).tolist(),
            "exceedances": count,
            "p_plus_one": (count + 1) / 10001,
        },
        boots,
        null,
    )


def clustered_stats(a, b, keys, rng):
    # Preserve first-occurrence cluster order used by the recovered source.
    diff = a - b
    n = len(diff)
    query = np.array([100 * diff[rng.integers(0, n, n)].mean() for _ in range(1000)])
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(str(key), []).append(i)
    indices = [np.array(v) for v in groups.values()]
    u = len(indices)
    draws = np.array(
        [
            100
            * diff[np.concatenate([indices[j] for j in rng.integers(0, u, u)])].mean()
            for _ in range(1000)
        ]
    )
    return (
        {
            "query_ci95_pp": np.percentile(query, [2.5, 97.5]).tolist(),
            "molecule_ci95_pp": np.percentile(draws, [2.5, 97.5]).tolist(),
            "molecules": u,
        },
        query,
        draws,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--inputs", type=Path, required=True, help="Root containing mass/ and decoy/"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "purpose": "New retained replay of recovered historical statistics protocol",
        "script_sha256": digest(__file__),
        "feature_order": FEATURES,
        "seeds": SEEDS,
        "rng_seed": 20260912,
        "query_bootstrap_resamples": 1000,
        "permutations": 10000,
        "cluster_bootstrap_resamples": 1000,
        "threads": args.threads,
        "versions": {k: importlib.metadata.version(k) for k in ["numpy", "lightgbm"]},
        "settings": {},
        "input_hashes": {},
    }
    query_rng = np.random.default_rng(20260912)
    cluster_rng = np.random.default_rng(20260912)
    started = time.time()
    for setting in ["mass", "decoy"]:
        dest = args.output / setting
        dest.mkdir()
        val, test = [read(args.inputs / setting / s) for s in ["val", "test"]]
        for s in ["val", "test"]:
            report["input_hashes"][setting + "/" + s] = digest(
                args.inputs / setting / s / "manifest.json"
            )
        assert not set(val["reference_keys"]) & set(test["reference_keys"])
        params = dict(
            objective="lambdarank",
            metric="ndcg",
            learning_rate=0.03,
            num_leaves=31,
            max_depth=5,
            min_data_in_leaf=200,
            feature_fraction=0.7,
            bagging_fraction=0.8,
            bagging_freq=5,
            lambda_l2=1.0,
            verbose=-1,
            num_threads=args.threads,
        )
        hits = []
        for seed in SEEDS:
            model = lgb.train(
                dict(params, random_state=seed),
                lgb.Dataset(
                    val["X"],
                    label=val["labels_canonical"],
                    group=np.diff(val["offsets"]),
                ),
                num_boost_round=200,
            )
            model.save_model(str(dest / f"model_seed_{seed}.txt"))
            scores = model.predict(test["X"], num_threads=args.threads)
            hit = correctness(scores, test)
            np.savez_compressed(
                dest / f"predictions_seed_{seed}.npz",
                scores=scores,
                correct=hit,
                original_query_ids=test["original_query_ids"],
                reference_keys=test["reference_keys"],
                offsets=test["offsets"],
            )
            hits.append(hit)
            print(setting, seed, "Hit@1", hit.mean() * 100, flush=True)
        model_hit = np.mean(hits, axis=0)
        strongest = "s_flare" if setting == "mass" else "s_iceberg"
        single_scores = test["X"][:, FEATURES.index(strongest)].astype(np.float64)
        zscores = np.empty(len(test["X"]))
        for a, b in zip(test["offsets"][:-1], test["offsets"][1:]):
            x = test["X"][a:b].astype(np.float64)
            zscores[a:b] = np.nan_to_num(((x - x.mean(0)) / (x.std(0) + 1e-8)).mean(1))
        base = {
            strongest: correctness(single_scores, test),
            "zmean": correctness(zscores, test),
        }
        np.savez_compressed(
            dest / "comparison_vectors.npz",
            model_correct=model_hit,
            strongest_correct=base[strongest],
            zmean_correct=base["zmean"],
            original_query_ids=test["original_query_ids"],
            reference_keys=test["reference_keys"],
        )
        rows = {}
        for name, baseline in base.items():
            q, boots, null = query_stats(model_hit, baseline, query_rng)
            c, cquery, clusters = clustered_stats(
                model_hit, baseline, test["reference_keys"], cluster_rng
            )
            rows[name] = {
                **q,
                "cluster_run": c,
                "model_hit1": float(model_hit.mean() * 100),
                "baseline_hit1": float(baseline.mean() * 100),
            }
            np.savez_compressed(
                dest / f"draws_{name}.npz",
                query_bootstrap_pp=boots,
                signflip_null_fraction=null,
                cluster_run_query_bootstrap_pp=cquery,
                molecule_bootstrap_pp=clusters,
            )
            print(setting, name, rows[name], flush=True)
        report["settings"][setting] = {
            "fitting_queries": len(val["offsets"]) - 1,
            "test_queries": len(test["offsets"]) - 1,
            "boosting_rounds": 200,
            "parameters": params,
            "comparisons": rows,
            "artifacts": {f.name: digest(f) for f in dest.iterdir()},
        }
        del val, test, hits
    report["seconds"] = time.time() - started
    write(args.output / "complete.json", report)


if __name__ == "__main__":
    main()
