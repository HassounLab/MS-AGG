#!/usr/bin/env python3
"""Pair retained primary mass/decoy predictions with fixed score baselines.

Report the mean of four individual-model metrics. Bootstrap reference molecules
with all their spectra, retaining the spectrum-weighted estimator. Save every
comparison vector, bootstrap draw and molecule-level sign-flip draw.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from reproduction.common import digest, load, write


def ranks(data, scores):
    result, top = [], []
    assert len(scores) == int(data["offsets"][-1]) and np.isfinite(scores).all()
    for i, (a, b) in enumerate(zip(data["offsets"][:-1], data["offsets"][1:])):
        qi = int(data["original_query_ids"][i])
        jitter = np.random.default_rng(qi * 13 + 7).random(b - a) * 1e-9
        order = np.argsort(scores[a:b].astype(float) + jitter)[::-1]
        hit = np.flatnonzero(
            data["candidate_keys"][a:b][order] == data["reference_keys"][i]
        )
        assert len(hit), "Reference missing from evaluation pool"
        result.append(int(hit[0]) + 1)
        top.append(int(a + order[0]))
    return np.asarray(result), np.asarray(top)


def paired(a, b, keys, seed, boot, permutations):
    a, b, keys = np.asarray(a, float), np.asarray(b, float), np.asarray(keys)
    assert a.ndim == 1 and a.shape == b.shape == keys.shape and len(a)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    d = a - b
    _, inverse = np.unique(keys, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=d)
    rng = np.random.default_rng(seed)
    query, cluster = np.empty(boot), np.empty(boot)
    for j in range(boot):
        query[j] = d[rng.integers(len(d), size=len(d))].mean() * 100
        sample = rng.integers(len(counts), size=len(counts))
        cluster[j] = sums[sample].sum() / counts[sample].sum() * 100
    null = np.empty(permutations)
    for j in range(permutations):
        signs = rng.integers(0, 2, size=len(counts)) * 2 - 1
        null[j] = np.dot(signs, sums) / len(d) * 100
    observed = float(d.mean() * 100)
    exceed = int(np.count_nonzero(np.abs(null) >= abs(observed) - 1e-12))
    report = dict(
        difference_pp=observed,
        query_ci95_pp=np.quantile(query, [0.025, 0.975]).tolist(),
        molecule_ci95_pp=np.quantile(cluster, [0.025, 0.975]).tolist(),
        molecule_signflip_p=(exceed + 1) / (permutations + 1),
        exceedances=exceed,
        permutations=permutations,
        bootstrap_resamples=boot,
        rng_seed=seed,
        queries=len(d),
        molecules=len(counts),
    )
    return report, dict(
        query_bootstrap_pp=query,
        molecule_bootstrap_pp=cluster,
        molecule_signflip_null_pp=null,
    )


def summarize(rank):
    return {
        **{f"h{k}": float(np.mean(rank <= k) * 100) for k in [1, 5, 10, 20]},
        "mrr": float(np.mean(1 / rank) * 100),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    protocol = json.loads((args.root / "protocol.json").read_text())
    seeds = protocol["seeds"]
    assert seeds == [0, 1, 42, 2024]
    missing = [
        str(
            args.root
            / "runs"
            / setting
            / config["algorithm"]
            / f"seed_{seed}"
            / "complete.json"
        )
        for setting, config in protocol["settings"].items()
        for seed in seeds
        if not (
            args.root
            / "runs"
            / setting
            / config["algorithm"]
            / f"seed_{seed}"
            / "complete.json"
        ).exists()
    ]
    assert not missing, ("Incomplete primary fits", missing)
    for name, checksum in protocol["source_hashes"].items():
        assert digest(args.root / "source" / name) == checksum
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "script_sha256": digest(__file__),
        "protocol_sha256": digest(args.root / "protocol.json"),
        "estimator": "mean individual-seed correctness per query; not score-ensemble accuracy",
        "sd_ddof": 1,
        "settings": {},
    }
    options = protocol["paired_statistics"]
    assert options["query_bootstrap_draws"] == options["molecule_bootstrap_draws"]
    for setting, config in protocol["settings"].items():
        dest = args.output / setting
        dest.mkdir()
        testpath = args.inputs / setting / "test"
        manifests = {
            s: digest(args.inputs / setting / s / "manifest.json")
            for s in ["val", "test"]
        }
        testmanifest = json.loads((testpath / "manifest.json").read_text())
        assert testmanifest["setting"] == setting and testmanifest["split"] == "test"
        assert digest(testpath / "features.npz") == testmanifest["features_sha256"]
        data = load(testpath / "features.npz")
        assert np.isfinite(data["X"]).all()
        perseed, hits, runhashes = {}, [], {}
        algorithm = config["algorithm"]
        for seed in seeds:
            run = args.root / "runs" / setting / algorithm / f"seed_{seed}"
            meta = json.loads((run / "complete.json").read_text())
            assert (meta["setting"], meta["algorithm"], meta["seed"]) == (
                setting,
                algorithm,
                seed,
            )
            assert (
                meta["script_sha256"]
                == protocol["source_hashes"]["replay_msgym_other.py"]
            )
            assert meta["manifest_sha256"] == manifests
            assert meta["fit_subset"] == "all validation queries"
            rounds = meta["parameters"].get(
                "iterations", meta["parameters"].get("boosting_rounds")
            )
            assert rounds == config["iterations"]
            if algorithm == "yetirank":
                assert meta["parameters"]["loss_function"] == "YetiRank"
            for name, checksum in meta["artifacts"].items():
                assert digest(run / name) == checksum, (run, name)
            z = load(run / "predictions.npz")
            for field in [
                "query_ids",
                "original_query_ids",
                "reference_keys",
                "reference_smiles",
            ]:
                assert np.array_equal(z[field], data[field]), (run, field)
            rank, top = ranks(data, z["scores"])
            assert np.array_equal(rank, z["rank_2d"])
            assert np.array_equal(data["candidate_smiles"][top], z["top1_smiles"])
            m = summarize(rank)
            assert all(abs(m[k] - meta["metrics"][k]) < 1e-10 for k in m)
            perseed[str(seed)] = m
            hits.append(rank == 1)
            runhashes[str(seed)] = digest(run / "complete.json")
        means = {
            k: {
                "mean": float(np.mean([v[k] for v in perseed.values()])),
                "sd": float(np.std([v[k] for v in perseed.values()], ddof=1)),
            }
            for k in next(iter(perseed.values()))
        }
        model_hit = np.mean(hits, axis=0)
        names = list(data["feature_names"])
        strongest = "s_flare" if setting == "mass" else "s_iceberg"
        assert len(names) == 19
        baseline_scores = {
            strongest: data["X"][:, names.index(strongest)].astype(float)
        }
        fusion = np.empty(len(data["X"]), float)
        for a, b in zip(data["offsets"][:-1], data["offsets"][1:]):
            x = data["X"][a:b].astype(float)
            fusion[a:b] = ((x - x.mean(0)) / (x.std(0) + 1e-8)).mean(1)
        baseline_scores["within_pool_zmean_19"] = fusion
        comparisons, baselines, vectors = {}, {}, {}
        for name, scores in baseline_scores.items():
            rank, top = ranks(data, scores)
            baselines[name] = summarize(rank)
            vectors[name] = (rank == 1).astype(float)
            np.savez_compressed(
                dest / f"baseline_{name}.npz",
                scores=scores,
                rank_2d=rank,
                top1_smiles=data["candidate_smiles"][top],
                reference_smiles=data["reference_smiles"],
                reference_keys=data["reference_keys"],
                query_ids=data["query_ids"],
                original_query_ids=data["original_query_ids"],
            )
            row, draws = paired(
                model_hit,
                vectors[name],
                data["reference_keys"],
                options["rng_seed"],
                options["query_bootstrap_draws"],
                options["molecule_signflip_draws"],
            )
            comparisons[name] = row
            np.savez_compressed(dest / f"draws_{name}.npz", **draws)
        np.savez_compressed(
            dest / "comparison_vectors.npz",
            model_correct=model_hit,
            seed_correct=np.asarray(hits),
            seeds=np.asarray(seeds),
            reference_keys=data["reference_keys"],
            query_ids=data["query_ids"],
            **vectors,
        )
        report["settings"][setting] = dict(
            algorithm=algorithm,
            seeds=seeds,
            input_manifests_sha256=manifests,
            run_complete_sha256=runhashes,
            per_seed=perseed,
            metrics=means,
            baselines=baselines,
            comparisons=comparisons,
            artifacts={f.name: digest(f) for f in dest.iterdir()},
        )
        print(setting, algorithm, means["h1"], comparisons, flush=True)
    write(args.output / "complete.json", report)


if __name__ == "__main__":
    main()
