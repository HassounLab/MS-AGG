"""Fit the formula pairwise ranker with a declared feature subset."""

import argparse
import os
from pathlib import Path
import json
import hashlib
import time
import numpy as np
from reproduction.training.linear_pairwise import formula


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subset", choices=["annotation", "derived", "all"])
    parser.add_argument("seed", type=int)
    parser.add_argument(
        "--data-root", type=Path, default=os.environ.get("MSAGG_DATA_ROOT")
    )
    parser.add_argument(
        "--output-root", type=Path, default=os.environ.get("MSAGG_OUTPUT_ROOT")
    )
    args = parser.parse_args()
    if args.data_root is None or args.output_root is None:
        parser.error(
            "Provide data and output roots via options or MSAGG environment variables"
        )
    subset, seed = args.subset, args.seed
    out = args.output_root / subset / f"seed_{seed}"
    if out.exists():
        raise FileExistsError(out)
    start = time.time()
    result = formula.run(seed, args.data_root, subset)
    pred = result["predictions"]
    ranks, ids = pred["rank"], pred["ids"]
    m, mu, sd = result["model"], result["mu"], result["sd"]
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        out / "test_predictions.npz",
        rank_2d=ranks,
        query_ids=ids,
        top1_smiles=pred["top"],
        reference_smiles=pred["ref"],
    )
    np.savez_compressed(
        out / "model.npz", coef=m.coef_, mu=mu, sd=sd, feature_names=result["names"]
    )
    split = np.load(result["root"] / "formula/lambdamart/seed_42/split.npz")
    fit = split["fit_query_ids"]
    selection = split["selection_query_ids"]
    assert not set(fit.tolist()) & set(selection.tolist())
    vx, vy, vo, vi, vnames = result["load"]("val")
    assert (
        np.isin(fit, vi).all()
        and np.isin(selection, vi).all()
        and len(fit) + len(selection) == len(vi)
    )
    with np.load(result["base"] / "val.npz") as z:
        correct = z["candidate_keys"] == np.repeat(z["reference_keys"], np.diff(vo))
    vs = m.decision_function((vx - mu) / sd)
    vh = []
    for i in np.flatnonzero(np.isin(vi, selection)):
        a, b = vo[i : i + 2]
        jitter = np.random.default_rng(int(vi[i]) * 13 + 7).random(b - a) * 1e-9
        vh.append(bool(correct[a + np.argmax(vs[a:b] + jitter)]))
    np.savez_compressed(
        out / "split.npz", fit_query_ids=fit, selection_query_ids=selection
    )
    res = {
        "subset": subset,
        "seed": seed,
        "n": len(ranks),
        "hit1": float(np.mean(ranks <= 1) * 100),
        "hit5": float(np.mean(ranks <= 5) * 100),
        "hit20": float(np.mean(ranks <= 20) * 100),
        "mrr": float(np.mean(1 / ranks) * 100),
        "val_hit1": float(np.mean(vh) * 100),
        "fit_queries": len(fit),
        "selection_queries": len(selection),
        "features": vnames,
        "C": 1,
        "max_negative_pairs_per_query": 64,
        "n_iter": int(m.n_iter_[0]),
        "selection": "original fixed-C single fit; held-out validation score recorded, no test-based selection",
        "original_source_sha256": hashlib.sha256(
            Path(formula.__file__).read_bytes()
        ).hexdigest(),
        "split_sha256": hashlib.sha256(fit.tobytes() + selection.tobytes()).hexdigest(),
        "elapsed_seconds": time.time() - start,
    }
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
