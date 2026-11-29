#!/usr/bin/env python3
"""Score retained top-1 structures using an explicit MCES convention.

Use 'unclipped' for the formula/mass/decoy convention and 'spectraverse'
for threshold-15 clipping, a 30-second solver limit, and flagged fallback.
This creates a new evaluation; it does not recover historical solver outputs.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
from pathlib import Path
import numpy as np
from reproduction.common import digest, load, write


def solve(task):
    from myopic_mces import MCES
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    pair, convention = task
    options = {"threads": 1, "msg": False}
    if convention == "spectraverse":
        options["timeLimit"] = 30
    try:
        result = MCES(
            *pair,
            threshold=15,
            i=0,
            solver="PULP_CBC_CMD",
            solver_options=options,
            always_stronger_bound=True,
            catch_errors=False,
        )
        value = float(result[1])
        if value < 0 or not np.isfinite(value):
            raise ValueError(f"Invalid evaluator return: {result}")
        return {
            "pair": pair,
            "value": min(value, 15.0) if convention == "spectraverse" else value,
            "fallback": False,
            "mode": int(result[3]),
        }
    except Exception as error:
        record = {"pair": pair, "error": str(error), "fallback": True}
        if convention == "spectraverse":
            record["value"] = 15.0
        return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--convention", choices=["unclipped", "spectraverse"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    z = load(args.predictions)
    pred, ref, ranks = z["top1_smiles"], z["reference_smiles"], z["rank_2d"]
    assert len(pred) == len(ref) == len(ranks) and len(ranks)
    pairs = [
        None if rank == 1 else (str(a), str(b)) for a, b, rank in zip(pred, ref, ranks)
    ]
    tasks = [(pair, args.convention) for pair in sorted(set(pairs) - {None})]
    with ProcessPoolExecutor(args.workers) as pool:
        records = list(pool.map(solve, tasks, chunksize=4))
    write(args.output / "pair_results.json", records)
    report = {
        "prediction_sha256": digest(args.predictions),
        "script_sha256": digest(__file__),
        "convention": args.convention,
        "threshold": 15,
        "queries": len(ranks),
        "versions": {
            n: importlib.metadata.version(n) for n in ["myopic-mces", "pulp", "rdkit"]
        },
    }
    if any("value" not in r for r in records):
        write(args.output / "incomplete.json", report)
        raise RuntimeError("MCES failed; pair-level errors retained, no mean reported")
    cache = {tuple(r["pair"]): r for r in records}
    values = np.array([0.0 if pair is None else cache[pair]["value"] for pair in pairs])
    fallback = np.array(
        [False if pair is None else cache[pair]["fallback"] for pair in pairs]
    )
    np.savez_compressed(
        args.output / "distances.npz",
        mces=values,
        fallback=fallback,
        original_query_ids=z["original_query_ids"],
    )
    report.update(
        mean=float(values.mean()),
        fallback_queries=int(fallback.sum()),
        distances_sha256=digest(args.output / "distances.npz"),
        pair_results_sha256=digest(args.output / "pair_results.json"),
    )
    write(args.output / "complete.json", report)


if __name__ == "__main__":
    main()
