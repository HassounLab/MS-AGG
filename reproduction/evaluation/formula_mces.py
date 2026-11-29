#!/usr/bin/env python3
"""Compute myopic MCES for the SAME retained headline formula predictions.

Keep the evaluator's lower bounds above threshold (do not clip at 15).
Record computation modes and failures; never silently omit failed molecules.
The resumable JSONL pair cache belongs to this run, not an unrelated experiment.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
import json
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
from reproduction.common import digest, load, write


def solve(pair):
    from myopic_mces import MCES

    RDLogger.DisableLog("rdApp.*")
    try:
        result = MCES(
            pair[0],
            pair[1],
            threshold=15,
            i=0,
            solver="PULP_CBC_CMD",
            solver_options={"threads": 1, "msg": False},
            always_stronger_bound=True,
            catch_errors=False,
        )
        if result[1] < 0 or not np.isfinite(result[1]):
            raise ValueError(str(result))
        return {"pair": pair, "distance": float(result[1]), "mode": int(result[3])}
    except Exception as error:
        return {"pair": pair, "error": str(error)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    predictions, all_pairs = {}, set()
    for f in sorted(args.runs.glob("headline/full/*/seed_*/predictions.npz")):
        z = load(f)
        pairs = [
            None if rank == 1 else (str(pred), str(ref))
            for pred, ref, rank in zip(
                z["top1_smiles"], z["reference_smiles"], z["rank_2d"]
            )
        ]
        predictions[str(f.parent.relative_to(args.runs))] = (f, z, pairs)
        all_pairs.update(p for p in pairs if p is not None)
    assert len(predictions) == 12
    cache_file = args.output / "pairs.jsonl"
    cache = {}
    if cache_file.exists():
        for line in cache_file.read_text().splitlines():
            record = json.loads(line)
            if "distance" in record:
                cache[tuple(record["pair"])] = record
    todo = sorted(all_pairs - cache.keys())
    print(len(all_pairs), "unique pairs;", len(todo), "to compute", flush=True)
    failures = []
    with cache_file.open("a") as out, ProcessPoolExecutor(args.workers) as pool:
        for i, record in enumerate(pool.map(solve, todo, chunksize=8)):
            out.write(json.dumps(record) + "\n")
            if "distance" in record:
                cache[tuple(record["pair"])] = record
            else:
                failures.append(record)
            if (i + 1) % 500 == 0:
                out.flush()
                print(i + 1, "/", len(todo), "pairs complete", flush=True)
    report = {
        "threshold": 15,
        "clipping": False,
        "solver": "PULP_CBC_CMD",
        "time_limit": None,
        "always_stronger_bound": True,
        "script_sha256": digest(__file__),
        "cache_sha256": digest(cache_file),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ["myopic-mces", "pulp", "rdkit"]
        },
        "failures": failures,
        "runs": {},
        "summaries": {},
        "sd_ddof": 1,
    }
    if failures:
        write(args.output / "incomplete.json", report)
        raise RuntimeError("MCES failures retained; no complete mean reported")
    by_algorithm = {}
    for name, (f, z, pairs) in predictions.items():
        values = np.asarray(
            [0.0 if pair is None else cache[pair]["distance"] for pair in pairs]
        )
        modes = np.asarray(
            [0 if pair is None else cache[pair]["mode"] for pair in pairs]
        )
        dest = args.output / (name.replace("/", "_") + ".npz")
        np.savez_compressed(dest, query_ids=z["query_ids"], mces=values, mode=modes)
        report["runs"][name] = {
            "mean": float(values.mean()),
            "n": len(values),
            "prediction_sha256": digest(f),
            "distances_sha256": digest(dest),
            "mode_counts": {
                str(k): int(v) for k, v in zip(*np.unique(modes, return_counts=True))
            },
        }
        by_algorithm.setdefault(name.split("/")[2], []).append(float(values.mean()))
    for name, values in by_algorithm.items():
        report["summaries"][name] = {
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)),
        }
    write(args.output / "complete.json", report)
    print(report["summaries"], flush=True)


if __name__ == "__main__":
    main()
