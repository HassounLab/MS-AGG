#!/usr/bin/env python3
"""Replay the earlier query-level analysis. Use spectraverse.py for the manuscript."""

import argparse
import json
from pathlib import Path
import numpy as np
from reproduction.common import digest, load, write
from reproduction.statistics.replay_legacy_statistics import (
    query_stats,
    clustered_stats,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--decoy-test", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "script_sha256": digest(__file__),
        "rng_seed": 20260912,
        "purpose": "New retained replay of original query/permutation and later cluster analyses",
        "numpy_version": np.__version__,
        "input_hashes": {},
        "settings": {},
    }
    pm = json.loads((args.predictions / "complete.json").read_text())

    def pred(tag, setting):
        path = args.predictions / (tag + ".npz")
        expected = pm["settings"][setting]["runs"][tag]["export_sha256"]
        assert digest(path) == expected
        report["input_hashes"][path.name] = expected
        return load(path)

    qr = np.random.default_rng(20260912)
    cr = np.random.default_rng(20260912)
    for setting, tag, ztag in [
        ("sv_j", "mlpj", "naivej"),
        ("sv_decoy18", "mlp_decoy18", "naive_decoy18"),
    ]:
        dest = args.output / setting
        dest.mkdir()
        runs = [pred(f"{tag}_s{s}", setting) for s in [0, 1, 42, 2024]]
        first = runs[0]
        for z in runs[1:]:
            assert np.array_equal(z["query_ids"], first["query_ids"])
            assert np.array_equal(z["reference_keys"], first["reference_keys"])
        zm = pred(ztag, setting)
        assert np.array_equal(zm["query_ids"], first["query_ids"])
        model = np.mean([z["correct"] for z in runs], axis=0)
        if setting == "sv_j":
            fl = pred("FLARE", setting)
            assert np.array_equal(fl["query_ids"], first["query_ids"])
            flare = fl["correct"].astype(float)
        else:
            m = json.loads((args.decoy_test / "manifest.json").read_text())
            assert digest(args.decoy_test / "structures.npz") == m["structures_sha256"]
            report["input_hashes"]["decoy_test/manifest.json"] = digest(
                args.decoy_test / "manifest.json"
            )
            with np.load(args.decoy_test / "structures.npz", allow_pickle=False) as z:
                keys = z["keys_2d"]
            vals = {}
            refs = {}
            for shard in m["shards"]:
                path = args.decoy_test / shard["file"]
                assert digest(path) == shard["sha256"]
                z = load(path)
                f = list(z["feature_names"]).index("s_flare")
                for i, (a, b) in enumerate(zip(z["offsets"][:-1], z["offsets"][1:])):
                    qi = int(z["original_query_ids"][i])
                    sc = (
                        z["X"][a:b, f].astype(float)
                        + np.random.default_rng(qi * 13).random(b - a) * 1e-9
                    )
                    winner = int(z["candidate_structure_ids"][a + int(np.argmax(sc))])
                    refs[qi] = keys[z["reference_structure_ids"][i]]
                    vals[qi] = float(keys[winner] == refs[qi])
            assert set(vals) == set(first["query_ids"])
            assert [refs[int(q)] for q in first["query_ids"]] == list(
                first["reference_keys"]
            )
            flare = np.array([vals[int(q)] for q in first["query_ids"]])
        np.savez_compressed(
            dest / "comparison_vectors.npz",
            model_correct=model,
            strongest_correct=flare,
            zmean_correct=zm["correct"],
            original_query_ids=first["query_ids"],
            reference_keys=first["reference_keys"],
        )
        rows = {}
        for name, baseline in [
            ("FLARE", flare),
            ("zmean", zm["correct"].astype(float)),
        ]:
            q, boots, null = query_stats(model, baseline, qr)
            c, cq, cb = clustered_stats(model, baseline, first["reference_keys"], cr)
            rows[name] = {**q, "cluster_run": c}
            np.savez_compressed(
                dest / f"draws_{name}.npz",
                query_bootstrap_pp=boots,
                signflip_null_fraction=null,
                cluster_run_query_bootstrap_pp=cq,
                molecule_bootstrap_pp=cb,
            )
            print(setting, name, rows[name], flush=True)
        report["settings"][setting] = {
            "test_queries": len(model),
            "comparisons": rows,
            "artifacts": {f.name: digest(f) for f in dest.iterdir()},
        }
    write(args.output / "complete.json", report)


if __name__ == "__main__":
    main()
