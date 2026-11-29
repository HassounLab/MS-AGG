#!/usr/bin/env python3
"""Export retained SV top-1 predictions and repair invalid MCES error sentinels.

The trusted legacy cache contains negative error sentinels, which are not
distances. Assign these the documented fallback of 15, retain a failure flag,
and report per-model counts. Do not modify the historical cache.
Higher-k hits are retained summaries, not reconstructible from top-1 alone.
"""

import argparse
import json
import pickle
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
from reproduction.common import digest, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    RDLogger.DisableLog("rdApp.*")
    cache_path = args.results / "sv_mces_cache.pkl"
    cache = pickle.load(cache_path.open("rb"))
    identities = {}

    def key(s):
        if s not in identities:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                raise ValueError("Invalid retained structure: " + s)
            identities[s] = Chem.MolToInchiKey(mol).split("-")[0]
        return identities[s]

    report = {
        "script_sha256": digest(__file__),
        "cache_sha256": digest(cache_path),
        "mces_invalid_policy": "negative/nonfinite/missing cache entry -> 15 with explicit failure flag",
        "mces_clipping": 15,
        "higher_k_provenance": "original retained per-seed hits, not inferred from top1",
        "settings": {},
        "inputs": {},
    }
    used_pairs = {}
    for setting, algorithms, baselines in [
        (
            "sv_j",
            {"LambdaMART": "lgbj", "YetiRank": "catj", "MLP": "mlpj"},
            ["FLARE", "naivej"],
        ),
        (
            "sv_decoy18",
            {
                "LambdaMART": "lgb_decoy18",
                "YetiRank": "cat_decoy18",
                "MLP": "mlp_decoy18",
            },
            ["naive_decoy18"],
        ),
    ]:
        summary = {"variants": {}, "baselines": {}, "runs": {}}
        expected_q = expected_gt = None
        for name, tag in list(algorithms.items()) + [(t, t) for t in baselines]:
            records = []
            seeds = (
                (
                    [0, 1, 42]
                    if setting == "sv_j" and name == "YetiRank"
                    else [0, 1, 42, 2024]
                )
                if name in algorithms
                else [None]
            )
            for seed in seeds:
                run = tag + (f"_s{seed}" if seed is not None else "")
                path = args.results / f"sv_ps_{run}.pkl"
                obj = pickle.load(path.open("rb"))
                q = sorted(obj["top1"])
                assert set(q) == set(obj["gt"])
                gt = [obj["gt"][i] for i in q]
                if expected_q is None:
                    expected_q, expected_gt = q, gt
                assert q == expected_q and gt == expected_gt
                pred = [obj["top1"][i] for i in q]
                keys = [key(s) for s in gt]
                correct = np.array([key(t) == g for t, g in zip(pred, keys)])
                assert abs(correct.mean() * 100 - obj["hits"][0]) < 1e-8, run
                vals, invalid = [], []
                for i, (g, t) in enumerate(zip(gt, pred)):
                    if correct[i]:
                        vals.append(0.0)
                        invalid.append(False)
                        continue
                    old = cache.get((g, t), float("nan"))
                    fail = not np.isfinite(old) or old < 0
                    val = 15.0 if fail else min(float(old), 15.0)
                    vals.append(val)
                    invalid.append(fail)
                    used_pairs[(g, t)] = {
                        "reference": g,
                        "prediction": t,
                        "distance": val,
                        "invalid_legacy_value": bool(fail),
                        "legacy_value": float(old) if np.isfinite(old) else None,
                    }
                out = args.output / f"{run}.npz"
                np.savez_compressed(
                    out,
                    query_ids=np.array(q),
                    reference_smiles=np.array(gt),
                    prediction_smiles=np.array(pred),
                    reference_keys=np.array(keys),
                    correct=correct,
                    mces=np.array(vals),
                    mces_fallback=np.array(invalid),
                )
                row = {
                    "h1": float(correct.mean() * 100),
                    "h5": obj["hits"][1],
                    "h20": obj["hits"][2],
                    "mces": float(np.mean(vals)),
                    "mces_fallback_count": int(sum(invalid)),
                    "n": len(q),
                    "source_sha256": digest(path),
                    "export_sha256": digest(out),
                }
                summary["runs"][run] = row
                records.append(row)
                report["inputs"][path.name] = digest(path)
            if name in algorithms:
                summary["variants"][name] = {
                    "n_seeds": len(records),
                    **{
                        k: [
                            float(np.mean([v[k] for v in records])),
                            float(np.std([v[k] for v in records], ddof=1)),
                        ]
                        for k in ["h1", "h5", "h20", "mces"]
                    },
                }
            else:
                summary["baselines"][name] = records[0]
        report["settings"][setting] = summary
        print(setting, summary["variants"], flush=True)
        print(
            "Fallback counts:",
            {k: v["mces_fallback_count"] for k, v in summary["runs"].items()},
            flush=True,
        )
    with (args.output / "mces_pairs.jsonl").open("w") as f:
        for pair in sorted(used_pairs):
            f.write(json.dumps(used_pairs[pair]) + "\n")
    report["exported_pairs_sha256"] = digest(args.output / "mces_pairs.jsonl")
    write(args.output / "complete.json", report)


if __name__ == "__main__":
    main()
