"""Train and evaluate the two-domain, 18-feature LambdaMART transfer experiment."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from reproduction.common import write

FEATURES = (
    "s_r3", "s_r2", "s_av", "s_ap", "pn_msn", "pn_msn_spec", "s_flare",
    "s_anchor_max", "s_anchor_posw", "nn_max_K10", "nn_max_K30", "nn_max_K100",
    "nn_mean_K100", "joint_spec_max", "joint_mol_max", "joint_mol_wmean",
    "joint_mol_top3", "s_jestr",
)
PARAMETERS = dict(objective="lambdarank", metric="ndcg", learning_rate=0.03,
                  num_leaves=31, max_depth=5, min_data_in_leaf=200,
                  feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=5,
                  lambda_l2=1.0, verbose=-1, random_state=0)


def groups(path):
    """Read canonical-match labels and candidate rows in original query order."""
    files = [path]
    if path.is_dir():
        manifest = json.loads((path / "manifest.json").read_text())
        files = [path / shard["file"] for shard in manifest["shards"]]
    previous = -1
    for file in files:
        with np.load(file, allow_pickle=False) as data:
            names = data["feature_names"].tolist()
            x = np.asarray(data["X"][:, [names.index(f) for f in FEATURES]], dtype=np.float32)
            np.nan_to_num(x, copy=False)
            y = data["labels_canonical"]
            ids, offsets = data["original_query_ids"], data["offsets"]
            if (len(offsets) != len(ids) + 1 or offsets[0] != 0 or offsets[-1] != len(x)
                    or len(y) != len(x) or np.any(np.diff(offsets) <= 0)
                    or not np.isin(y, (0, 1)).all()):
                raise ValueError(f"Invalid candidate groups in {file}")
            for qi, a, b in zip(ids, offsets, offsets[1:]):
                if qi <= previous:
                    raise ValueError("Expected unique queries in ascending original-ID order")
                previous = int(qi)
                yield previous, x[a:b], y[a:b]


def training_matrix(path, cap=None):
    rng = np.random.default_rng(7)
    rows, labels, sizes = [], [], []
    for _, x, y in groups(path):
        if cap and len(y) > cap:
            pos, neg = np.flatnonzero(y), np.flatnonzero(y == 0)
            if len(pos) > cap:
                raise ValueError("Positive candidates exceed the training cap")
            keep = np.sort(np.r_[pos, rng.choice(neg, cap - len(pos), replace=False)])
            x, y = x[keep], y[keep]
        rows.append(x)
        labels.append(y)
        sizes.append(len(y))
    return np.vstack(rows), np.concatenate(labels), np.asarray(sizes)


def fit(matrix, rounds=200, initial=None):
    x, y, sizes = matrix
    return lgb.train(PARAMETERS, lgb.Dataset(x, label=y, group=sizes),
                     num_boost_round=rounds, init_model=initial)


def metrics(ranks):
    ranks = np.asarray(ranks)
    return {"n": len(ranks), **{f"h{k}": float(100 * np.mean(ranks <= k))
                                for k in (1, 5, 10, 20)},
            "mrr": float(100 * np.mean(1 / ranks))}


def evaluate(models, path):
    ranks = {name: [] for name in models}
    for qi, x, y in groups(path):
        jitter = np.random.default_rng(qi * 13).random(len(y)) * 1e-9
        for name, model in models.items():
            scores = model.predict(x, num_threads=1).astype(np.float32)
            order = np.argsort(scores + jitter)[::-1]
            hits = np.flatnonzero(y[order])
            ranks[name].append(int(hits[0]) + 1 if len(hits) else len(y) + 1)
    return {name: metrics(values) for name, values in ranks.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for dataset in ("msgym", "sv"):
        for split in ("val", "test"):
            parser.add_argument(f"--{dataset}-{split}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for val, test in [(args.msgym_val, args.msgym_test), (args.sv_val, args.sv_test)]:
        if val.samefile(test):
            raise ValueError("Validation and test inputs must be separate")
    mass = training_matrix(args.msgym_val)
    sv = training_matrix(args.sv_val, cap=10000)
    mass_model, sv_model = fit(mass), fit(sv)
    fine_tuned = fit(mass, rounds=100, initial=sv_model)
    joint = fit(tuple(np.concatenate((a, b)) for a, b in zip(sv, mass)))
    del sv, mass
    models = {"massspecgym": mass_model, "spectraverse": sv_model, "joint": joint}
    results = {
        "massspecgym": evaluate({**models, "spectraverse_finetuned": fine_tuned}, args.msgym_test),
        "spectraverse": evaluate(models, args.sv_test),
    }
    write(args.output, results)


if __name__ == "__main__":
    main()
