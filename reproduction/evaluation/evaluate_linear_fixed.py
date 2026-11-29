"""Evaluate pointwise logistic regression or fixed rules on retained features."""

import argparse
import json
import os
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "setting", choices=["mass", "formula", "decoy", "sv_pubchem", "sv_decoy"]
    )
    parser.add_argument("task", choices=["point", "fixed"])
    parser.add_argument(
        "--data-root", type=Path, default=os.environ.get("MSAGG_DATA_ROOT")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.data_root is None:
        parser.error("Provide --data-root or MSAGG_DATA_ROOT")
    pool, task, r, output = args.setting, args.task, args.data_root, args.output
    output.mkdir(parents=True, exist_ok=False)
    release = r / "features"
    old = r / "massspecgym"
    sv = pool.startswith("sv_")

    def path(split):
        if pool == "mass":
            return (
                r
                / f"features/massspecgym/mass/{split}/features.npz"
            )
        if pool == "formula":
            return release / "massspecgym/formula" / f"{split}.npz"
        return release / "massspecgym/decoy" / split / "features.npz"

    def gym(split):
        f = np.load(path(split))
        x = f["X"]
        names = list(f["feature_names"])
        with np.load(old / "inputs" / f"{pool}_{split}.npz") as z:
            assert np.array_equal(
                z["query_ids"], f["original_query_ids"]
            ) and np.array_equal(z["offsets"], f["offsets"])
            x[:, names.index("s_iceberg")] = z["iceberg"]
        assert len(names) == 19
        return f, x

    def test_batches():
        if not sv:
            z, x = gym("test")
            yield (
                x,
                z["original_query_ids"],
                z["offsets"],
                z["candidate_keys"],
                z["reference_keys"],
                z["candidate_smiles"],
                z["reference_smiles"],
                z["labels_canonical"],
            )
            return
        d = release / "spectraverse" / pool[3:] / "test"
        m = json.loads((d / "manifest.json").read_text())
        assert len(m["features"]) == 18
        with np.load(d / "structures.npz") as z:
            keys = z["keys_2d"]
            sm = z["smiles"]
        for shard in m["shards"]:
            with np.load(d / shard["file"]) as z:
                idx = z["candidate_structure_ids"]
                ref = z["reference_structure_ids"]
                # Look up top-1 via ids to avoid materializing millions of SMILES.
                yield (
                    z["X"],
                    z["original_query_ids"],
                    z["offsets"],
                    keys[idx],
                    keys[ref],
                    (sm, idx),
                    sm[ref],
                    z["labels_canonical"],
                )

    if task == "point":
        if sv:
            d = r / "selection/inputs" / pool
            q = np.load(d / "queries.npz")
            x = np.load(d / "X.npy", mmap_mode="r")
            y = np.load(d / "labels_canonical.npy")
            off = q["offsets"]
            fit = q["training_indices"]
        else:
            q, x = gym("val")
            y = q["labels_canonical"]
            off = q["offsets"]
            ids = np.load(old / pool / "mlp/seed_42/split.npz")["fit_query_ids"]
            fit = np.flatnonzero(np.isin(q["original_query_ids"], ids))
            assert len(fit) == len(ids)
        mask = np.zeros(len(off) - 1, bool)
        mask[fit] = True
        take = np.repeat(mask, np.diff(off))
        x = x[take]
        y = y[take]
        del take
        if sv:
            sc = StandardScaler(copy=False)
            x = sc.fit_transform(x)
            mu, sd = sc.mean_, sc.scale_
        else:
            mu = x.mean(0)
            sd = x.std(0)
            sd[sd < 1e-12] = 1
            x = (x - mu) / sd
        model = LogisticRegression(
            C=1,
            solver="lbfgs",
            max_iter=2000,
            tol=1e-4,
            class_weight="balanced",
            fit_intercept=True,
            random_state=42,
        )
        model.fit(x, y)
        assert model.n_iter_[0] < 2000
        np.savez(
            output / f"{pool}_{task}_model.npz",
            mu=mu,
            sd=sd,
            coef=model.coef_,
            intercept=model.intercept_,
            iterations=model.n_iter_,
        )
        del x, y
    records = {}
    for x, ids, off, keys, refs, sm, rsm, labels in test_batches():
        if task == "point":
            sc = model.decision_function((x - mu) / sd)
        for i, (a, b) in enumerate(zip(off, off[1:])):
            if task == "fixed":
                ranks = rankdata(-x[a:b], method="average", axis=0)
                scores = dict(
                    rankproduct=-np.log(ranks).mean(1),
                    rrf=(1 / (60 + ranks)).sum(1),
                    borda=-ranks.sum(1),
                )
            else:
                scores = {task: sc[a:b]}
            jit = (
                np.random.default_rng(int(ids[i]) * 13 + (0 if sv else 7)).random(b - a)
                * 1e-9
            )
            for name, v in scores.items():
                order = np.argsort(v.astype(float) + jit)[::-1]
                j = a + order[0]
                top = sm[0][sm[1][j]] if sv else sm[j]
                rank = int(np.flatnonzero(keys[a:b][order] == refs[i])[0]) + 1
                canon = int(np.flatnonzero(labels[a:b][order])[0]) + 1
                records.setdefault(name, []).append((ids[i], rank, top, rsm[i], canon))
    for name, rows in records.items():
        ids, rank, top, ref, canon = zip(*rows)
        np.savez_compressed(
            output / f"{pool}_{name}.npz",
            ids=ids,
            rank=rank,
            top=top,
            ref=ref,
            canonical=canon,
        )
        print(
            name,
            len(rank),
            [(np.array(rank) <= k).mean() * 100 for k in [1, 5, 20]],
            flush=True,
        )


if __name__ == "__main__":
    main()
