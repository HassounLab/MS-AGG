"""Manuscript pairwise fitting with retained sampling and ranking conventions."""

from pathlib import Path
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def run(sampling_seed, data_root, pool):
    root = Path(data_root)

    inputs = root / "selection/inputs" / ("sv_" + pool)
    release = root / "features"
    data = release / "spectraverse" / pool
    with np.load(inputs / "queries.npz") as split:
        fit = np.sort(split["training_indices"])
        off = split["offsets"]
        ids = split["original_query_ids"]
        assert not np.intersect1d(fit, split["evaluation_indices"]).size
    X = np.load(inputs / "X.npy", mmap_mode="r")
    y = np.load(inputs / "labels_canonical.npy", mmap_mode="r")
    scaler = StandardScaler()
    mask = np.zeros(len(ids), bool)
    mask[fit] = True
    for start in range(0, len(ids), 128):
        stop = min(len(ids), start + 128)
        use = np.repeat(mask[start:stop], np.diff(off[start : stop + 1]))
        scaler.partial_fit(X[off[start] : off[stop]][use])
    mu, sd = scaler.mean_, scaler.scale_

    def normalize(x):
        return (np.where(np.isnan(x), mu, x) - mu) / sd

    rng = np.random.default_rng(sampling_seed)
    pairs = []
    for i in fit:
        a, b = off[i : i + 2]
        pos = np.flatnonzero(y[a:b] > 0)
        neg = np.flatnonzero(y[a:b] == 0)
        if len(pos) and len(neg):
            neg = rng.choice(neg, min(64, len(neg)), replace=False)
            pairs.append(normalize(X[a + pos[0]]) - normalize(X[a + neg]))
    d = np.concatenate(pairs)
    model = LogisticRegression(
        C=1,
        solver="lbfgs",
        tol=1e-4,
        max_iter=2000,
        fit_intercept=False,
        random_state=sampling_seed,
    )
    model.fit(np.concatenate([d, -d]), np.r_[np.ones(len(d)), np.zeros(len(d))])
    assert model.n_iter_[0] < 2000
    print("Fitted", len(pairs), len(d), flush=True)
    del pairs, d
    manifest = json.loads((data / "test/manifest.json").read_text())
    assert (
        manifest["features"]
        == json.loads((data / "val/manifest.json").read_text())["features"]
    )
    assert len(manifest["features"]) == 18
    with np.load(data / "test/structures.npz") as z:
        keys = z["keys_2d"]
    ranks = []
    query = []
    refs = []
    top = []
    true = []
    structures = np.load(data / "test/structures.npz")["smiles"]
    for item in manifest["shards"]:
        with np.load(data / "test" / item["file"]) as z:
            assert list(z["feature_names"]) == manifest["features"]
            sc = model.decision_function(normalize(z["X"]))
            offset = z["offsets"]
            candidate = z["candidate_structure_ids"]
            ref = z["reference_structure_ids"]
            q = z["original_query_ids"]
        for i, qi in enumerate(q):
            a, b = offset[i : i + 2]
            order = np.argsort(
                sc[a:b] + np.random.default_rng(int(qi) * 13).random(b - a) * 1e-9
            )[::-1]
            top.append(str(structures[candidate[a + order[0]]]))
            true.append(str(structures[ref[i]]))
            key = keys[ref[i]]
            ranks.append(1 + np.flatnonzero(keys[candidate[a:b][order]] == key)[0])
            query.append(qi)
            refs.append(key)
    rank = np.asarray(ranks)
    assert len(set(query)) == len(rank) == manifest["queries"]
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
        predictions=dict(ids=query, rank=rank, top=top, ref=true),
        model=model,
        mu=mu,
        sd=sd,
    )
