#!/usr/bin/env python3
"""Train one declared validation-only ranker/seed and retain its model and scores."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import time
import numpy as np
from reproduction.common import digest, write


def collect(X, y, offsets, indices, cap, seed):
    rng = np.random.default_rng(seed * 31 + 7)
    xx = []
    yy = []
    groups = []
    for i in indices:
        a, b = offsets[i : i + 2]
        x = X[a:b]
        target = y[a:b]
        if cap and b - a > cap:
            pos = np.flatnonzero(target)
            neg = np.flatnonzero(target == 0)
            assert len(pos) <= cap
            keep = np.sort(np.r_[pos, rng.choice(neg, cap - len(pos), replace=False)])
            x = x[keep]
            target = target[keep]
        xx.append(x)
        yy.append(target)
        groups.append(len(target))
    return np.concatenate(xx), np.concatenate(yy), np.asarray(groups)


def rank_metrics(scores, offsets, qids, yc, yk, tie_add):
    rc = []
    rk = []
    for i, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
        order = np.argsort(
            scores[a:b].astype(float)
            + np.random.default_rng(int(qids[i]) * 13 + tie_add).random(b - a) * 1e-9
        )[::-1]
        c = np.flatnonzero(yc[a:b][order])
        k = np.flatnonzero(yk[a:b][order])
        assert len(c) and len(k)
        rc.append(int(c[0]) + 1)
        rk.append(int(k[0]) + 1)
    return np.asarray(rc), np.asarray(rk)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--setting", required=True)
    p.add_argument(
        "--algorithm", choices=["lambdamart", "yetirank", "mlp"], required=True
    )
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    protocol = json.loads(args.protocol.read_text())
    conf = protocol["settings"][args.setting]
    assert args.seed in protocol["seeds"]
    src = args.inputs / args.setting
    im = json.loads((src / "complete.json").read_text())
    assert im["protocol_sha256"] == digest(args.protocol)
    for fn, h in im["files"].items():
        assert digest(src / fn) == h, fn
    args.output.mkdir(parents=True, exist_ok=False)
    with np.load(src / "queries.npz", allow_pickle=False) as z:
        q = {k: z[k] for k in z.files}
    X = np.load(src / "X.npy", mmap_mode="r")
    yc = np.load(src / "labels_canonical.npy", mmap_mode="r")
    yk = np.load(src / "labels_2d.npy", mmap_mode="r")
    cap = (
        10000
        if args.setting.startswith("sv_") and args.algorithm == "lambdamart"
        else 5000
        if args.setting.startswith("sv_") and args.algorithm == "yetirank"
        else None
    )
    xt, yt, gt = collect(X, yc, q["offsets"], q["training_indices"], cap, args.seed)
    xe, ye, ge = collect(X, yc, q["offsets"], q["evaluation_indices"], None, args.seed)
    ev = q["evaluation_indices"]
    ke = np.concatenate([yk[q["offsets"][i] : q["offsets"][i + 1]] for i in ev])
    oe = np.r_[0, np.cumsum(ge)]
    assert np.isfinite(xt).all() and np.isfinite(xe).all()
    meta = {
        "setting": args.setting,
        "algorithm": args.algorithm,
        "seed": args.seed,
        "purpose": "New validation-only selection verification",
        "protocol_sha256": digest(args.protocol),
        "script_sha256": digest(__file__),
        "prepared_input_sha256": digest(src / "complete.json"),
        "training_queries": len(gt),
        "evaluation_queries": len(ge),
        "training_cap": cap,
        "evaluation_cap": None,
        "versions": {
            n: importlib.metadata.version(n)
            for n in ["numpy", "lightgbm", "catboost", "torch"]
        },
        "threads": args.threads,
    }
    write(args.output / "started.json", meta)
    start = time.time()
    print(args.setting, args.algorithm, args.seed, xt.shape, flush=True)
    if args.algorithm == "lambdamart":
        import lightgbm as lgb

        params = dict(
            objective="lambdarank",
            metric="ndcg",
            learning_rate=0.03,
            num_leaves=31,
            min_data_in_leaf=200,
            verbose=-1,
            random_state=args.seed,
            num_threads=args.threads,
        )
        if args.setting != "mass":
            params.update(
                max_depth=5,
                feature_fraction=0.7,
                bagging_fraction=0.8,
                bagging_freq=5,
                lambda_l2=1.0,
            )
        if args.setting == "formula" or args.setting.startswith("sv_"):
            params.update(bagging_seed=args.seed, feature_fraction_seed=args.seed)
        rounds = conf["lambdamart_rounds"]
        model = lgb.train(
            params, lgb.Dataset(xt, label=yt, group=gt), num_boost_round=rounds
        )
        model.save_model(str(args.output / "model.txt"))
        model = lgb.Booster(model_file=str(args.output / "model.txt"))
        score = model.predict(xe, num_threads=args.threads)
        params["rounds"] = rounds
    elif args.algorithm == "yetirank":
        import catboost as cb

        params = dict(
            iterations=conf["yetirank_rounds"],
            depth=6,
            learning_rate=0.05,
            loss_function="YetiRank",
            random_seed=args.seed,
            verbose=50,
            thread_count=args.threads,
            allow_writing_files=False,
        )
        fit = {}
        if args.setting.startswith("sv_"):
            params.update(
                eval_metric="NDCG:top=10;type=Exp",
                use_best_model=True,
                od_type="Iter",
                od_wait=30,
            )
            fit["eval_set"] = cb.Pool(
                xe, label=ye.astype(float), group_id=np.repeat(np.arange(len(ge)), ge)
            )
        model = cb.CatBoostRanker(**params)
        model.fit(
            cb.Pool(
                xt, label=yt.astype(float), group_id=np.repeat(np.arange(len(gt)), gt)
            ),
            **fit,
        )
        model.save_model(str(args.output / "model.cbm"))
        model = cb.CatBoostRanker().load_model(str(args.output / "model.cbm"))
        score = model.predict(xe, thread_count=args.threads)
        meta["retained_trees"] = model.tree_count_
        meta["actual_loss"] = model.get_all_params()["loss_function"]
    else:
        import torch
        from torch import nn

        device = conf["mlp_device"]
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Protocol requires CUDA")
        torch.set_num_threads(args.threads)
        torch.manual_seed(args.seed)
        eps = 1e-8 if args.setting in ["mass", "decoy"] else 1e-6
        mu = xt.mean(0)
        sd = xt.std(0) + eps
        xn = (xt - mu) / sd
        bounds = np.r_[0, np.cumsum(gt)]
        model = nn.Sequential(
            nn.Linear(xt.shape[1], 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        for epoch in range(1, 6):
            order = (
                np.arange(len(gt))
                if args.setting in ["mass", "decoy"]
                else np.random.RandomState(args.seed * 1000 + epoch).permutation(
                    len(gt)
                )
            )
            total = 0.0
            for i in order:
                a, b = bounds[i : i + 2]
                target = torch.as_tensor(yt[a:b], dtype=torch.float32, device=device)
                if not target.sum():
                    continue
                if args.setting not in ["mass", "decoy"]:
                    target = target / (target.sum() + 1e-9)
                sc = model(torch.as_tensor(xn[a:b], device=device)).squeeze(1)
                loss = -(target * torch.log_softmax(sc, 0)).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss)
            print(
                "epoch",
                epoch,
                "loss",
                total / len(gt),
                "seconds",
                time.time() - start,
                flush=True,
            )
        model.eval()
        score = []
        with torch.no_grad():
            for a, b in zip(oe[:-1], oe[1:]):
                score.append(
                    model(torch.as_tensor((xe[a:b] - mu) / sd, device=device))
                    .squeeze(1)
                    .cpu()
                    .numpy()
                )
        score = np.concatenate(score)
        np.savez_compressed(
            args.output / "weights.npz",
            **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
        )
        np.savez_compressed(args.output / "normalization.npz", mean=mu, scale=sd)
        params = {
            "architecture": [xt.shape[1], 64, 64, 1],
            "epochs": 5,
            "learning_rate": 0.001,
            "device": device,
            "epsilon": eps,
            "query_order": "fixed"
            if args.setting in ["mass", "decoy"]
            else "seeded shuffle per epoch",
        }
    score = np.asarray(score)
    assert len(score) == len(ye) and np.isfinite(score).all()
    tie_add = 7 if args.setting in ["mass", "decoy"] else 0
    rc, rk = rank_metrics(score, oe, q["original_query_ids"][ev], ye, ke, tie_add)
    np.savez_compressed(
        args.output / "predictions.npz",
        scores=score,
        offsets=oe,
        rank_canonical=rc,
        rank_2d=rk,
        labels_canonical=ye,
        labels_2d=ke,
        original_query_ids=q["original_query_ids"][ev],
        reference_keys=q["reference_keys"][ev],
    )
    meta.update(
        parameters=params,
        metrics={
            "hit1_2d": float((rk == 1).mean() * 100),
            "hit1_canonical": float((rc == 1).mean() * 100),
        },
        elapsed_seconds=time.time() - start,
    )
    meta["files"] = {p.name: digest(p) for p in args.output.iterdir()}
    write(args.output / "complete.json", meta)
    print(meta["metrics"], flush=True)


if __name__ == "__main__":
    main()
