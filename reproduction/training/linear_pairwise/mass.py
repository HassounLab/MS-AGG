"""Manuscript pairwise fitting with retained sampling and ranking conventions."""

from pathlib import Path
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def run(sampling_seed, data_root):
    r = Path(data_root)
    root = r / "massspecgym"
    p = r / "features/massspecgym/mass"
    q = np.load(p / "val/features.npz")
    off = q["offsets"]
    ids = q["original_query_ids"]
    lookup = {int(k): i for i, k in enumerate(ids)}
    fit_ids = np.load(root / "mass/mlp/seed_42/split.npz")["fit_query_ids"]
    fit = np.array([lookup[int(k)] for k in fit_ids])
    assert np.array_equal(ids[fit], fit_ids)

    def update(x, ids, offset, part):
        with np.load(root / "inputs" / f"mass_{part}.npz") as z:
            assert np.array_equal(ids, z["query_ids"]) and np.array_equal(
                offset, z["offsets"]
            )
            x[:, list(z["feature_names"]).index("s_iceberg")] = z["iceberg"]

    x = q["X"]
    update(x, q["original_query_ids"], off, "val")
    y = q["labels_canonical"]
    mask = np.zeros(len(off) - 1, bool)
    mask[fit] = True
    xf = x[np.repeat(mask, np.diff(off))]
    mu = xf.mean(0)
    sd = xf.std(0)
    sd[sd < 1e-12] = 1
    del xf
    x = (x - mu) / sd
    ds = []
    rng = np.random.default_rng(sampling_seed)
    for i in fit:
        a, b = off[i : i + 2]
        pos = np.flatnonzero(y[a:b] > 0)
        neg = np.flatnonzero(y[a:b] == 0)
        if len(pos) and len(neg):
            neg = rng.choice(neg, min(64, len(neg)), replace=False)
            ds.append(x[a + pos[0]] - x[a + neg])
    d = np.concatenate(ds)
    del x, ds
    m = LogisticRegression(
        C=1,
        fit_intercept=False,
        max_iter=2000,
        tol=1e-4,
        solver="lbfgs",
        random_state=sampling_seed,
    ).fit(np.concatenate([d, -d]), np.r_[np.ones(len(d)), np.zeros(len(d))])
    assert m.n_iter_[0] < 2000
    z = np.load(p / "test/features.npz")
    x = z["X"]
    ids = z["original_query_ids"]
    off = z["offsets"]
    update(x, ids, off, "test")
    sc = m.decision_function((x - mu) / sd)
    keys = z["candidate_keys"]
    refs = z["reference_keys"]
    rank = []
    topidx = []
    for qi, a, b, ref in zip(ids, off[:-1], off[1:], refs):
        order = np.argsort(
            sc[a:b] + np.random.default_rng(int(qi) * 13 + 7).random(b - a) * 1e-9
        )[::-1]
        topidx.append(a + order[0])
        rank.append(1 + np.flatnonzero(keys[a:b][order] == ref)[0])
    rank = np.asarray(rank)
    print(
        json.dumps(
            dict(
                seed=sampling_seed,
                n=len(rank),
                hits={k: 100 * float(np.mean(rank <= k)) for k in [1, 5, 10, 20]},
                mrr=100 * float(np.mean(1 / rank)),
            )
        ),
        flush=True,
    )
    return dict(
        predictions=dict(
            ids=ids,
            rank=rank,
            top=z["candidate_smiles"][topidx],
            ref=z["reference_smiles"],
        ),
        model=m,
        mu=mu,
        sd=sd,
    )
