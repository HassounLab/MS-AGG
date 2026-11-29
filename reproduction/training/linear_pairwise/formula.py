"""Manuscript pairwise fitting with retained sampling and ranking conventions."""

from pathlib import Path
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def run(sampling_seed, data_root, subset="all"):
    if subset not in {"all", "annotation", "derived"}:
        raise ValueError("Unknown feature subset")
    r = Path(data_root) / "massspecgym"
    base = r.parent / "features/massspecgym/formula"

    def load(split):
        with (
            np.load(base / f"{split}.npz") as z,
            np.load(r / "inputs" / f"formula_{split}.npz") as up,
        ):
            names = list(z["feature_names"])
            ids = z["original_query_ids"]
            off = z["offsets"]
            assert (
                np.array_equal(up["offsets"], off)
                and np.array_equal(up["query_ids"], ids)
                and list(up["feature_names"]) == names
            )
            x = z["X"]
            x[:, names.index("s_iceberg")] = up["iceberg"]
            y = z["labels_canonical"]
            annotation = {"s_flare", "s_jestr", "s_iceberg"}
            selected = [
                i
                for i, n in enumerate(names)
                if subset == "all" or ((n in annotation) == (subset == "annotation"))
            ]
            return x[:, selected], y, off, ids, [names[i] for i in selected]

    x, y, o, ids, names = load("val")
    fit_ids = np.load(r / "formula/lambdamart/seed_42/split.npz")["fit_query_ids"]
    models = {}
    for tag, mask in [("matched", np.isin(ids, fit_ids))]:
        rows = np.repeat(mask, np.diff(o))
        mu = x[rows].mean(0)
        sd = x[rows].std(0)
        sd[sd < 1e-12] = 1
        z = (x - mu) / sd
        ds = []
        rng = np.random.default_rng(sampling_seed)
        for i in np.where(mask)[0]:
            a, b = o[i : i + 2]
            pos = np.flatnonzero(y[a:b] > 0)
            neg = np.flatnonzero(y[a:b] == 0)
            if len(pos) and len(neg):
                neg = rng.choice(neg, min(64, len(neg)), replace=False)
                ds.append(z[a + pos[0]] - z[a + neg])
        d = np.concatenate(ds)
        del ds, z
        m = LogisticRegression(
            C=1,
            solver="lbfgs",
            tol=1e-4,
            max_iter=2000,
            fit_intercept=False,
            random_state=sampling_seed,
        ).fit(np.concatenate([d, -d]), np.r_[np.ones(len(d)), np.zeros(len(d))])
        models[tag] = (m, mu, sd)
        del d
    del x, y
    x, y, o, ids, names = load("test")
    with np.load(base / "test.npz") as z:
        keys = z["reference_keys"]
        y2 = z["candidate_keys"] == np.repeat(keys, np.diff(o))
    res = {}
    for tag, (m, mu, sd) in models.items():
        sc = m.decision_function((x - mu) / sd)
        ranks = []
        r2 = []
        topidx = []
        for i, (a, b) in enumerate(zip(o, o[1:])):
            order = np.argsort(
                sc[a:b]
                + np.random.default_rng(int(ids[i]) * 13 + 7).random(b - a) * 1e-9
            )[::-1]
            topidx.append(a + order[0])
            ranks.append(1 + np.flatnonzero(y[a:b][order] > 0)[0])
            r2.append(1 + np.flatnonzero(y2[a:b][order])[0])
        res[tag] = {
            "canonical": float(np.mean(np.array(ranks) == 1) * 100),
            "2d": float(np.mean(np.array(r2) == 1) * 100),
            "weights": dict(zip(names, m.coef_[0].tolist())),
        }
        if tag == "matched":
            matched = (np.array(r2) == 1).astype(float)
    rank = np.asarray(r2)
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
    with np.load(base / "test.npz") as data:
        predictions = dict(
            ids=ids,
            rank=rank,
            top=data["candidate_smiles"][topidx],
            ref=data["reference_smiles"],
        )
    return dict(
        predictions=predictions,
        model=m,
        mu=mu,
        sd=sd,
        names=names,
        load=load,
        base=base,
        root=r,
    )
