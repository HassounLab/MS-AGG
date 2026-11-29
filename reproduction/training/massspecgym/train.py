"""Train a retained MassSpecGym model or feature ablation."""

import argparse
import os
import json
import time
import hashlib
from pathlib import Path
import numpy as np
from reproduction.training.selection.run_selection_verification import (
    collect,
    rank_metrics,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting", choices=["mass", "formula", "decoy"])
    parser.add_argument("algorithm", choices=["lambdamart", "yetirank", "mlp"])
    parser.add_argument("seed", type=int)
    parser.add_argument(
        "--data-root", type=Path, default=os.environ.get("MSAGG_DATA_ROOT")
    )
    parser.add_argument(
        "--output-root", type=Path, default=os.environ.get("MSAGG_OUTPUT_ROOT")
    )
    parser.add_argument(
        "--feature-subset",
        choices=[
            "annotation",
            "derived",
            "flare",
            "jestr",
            "iceberg",
            "flare_jestr",
            "flare_iceberg",
            "jestr_iceberg",
            "iceberg_jestr",
            "flare_jestr_iceberg",
        ],
    )
    args = parser.parse_args()
    if args.data_root is None or args.output_root is None:
        parser.error(
            "Provide data and output roots via options or MSAGG environment variables"
        )
    R = args.data_root
    OLD = R / "selection"
    setting, alg, seed, threads = args.setting, args.algorithm, args.seed, 8
    variant = args.feature_subset
    output_root = (
        args.output_root / "ablations" / variant if variant else args.output_root
    )
    out = output_root / setting / alg / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "test_result.json").exists():
        print("ALREADY COMPLETE", out)
        return
    t0 = time.time()
    if setting == "mass":
        p = (
            R
            / "features/massspecgym/mass/val/features.npz"
        )
        with np.load(p) as z:
            X = z["X"]
            yc = z["labels_canonical"]
            off = z["offsets"]
            ids = z["original_query_ids"]
            ck = z["candidate_keys"]
            rk = z["reference_keys"]
        yk = ck == np.repeat(rk, np.diff(off))
        perm = np.random.default_rng(12345).permutation(len(ids))
        n = round(0.1 * len(ids))
        fit = np.sort(perm[n:])
        ev = np.sort(perm[:n])
    else:
        p = OLD / "inputs" / setting
        with np.load(p / "queries.npz") as z:
            off = z["offsets"]
            ids = z["original_query_ids"]
            fit = z["training_indices"]
            ev = z["evaluation_indices"]
        X = np.load(p / "X.npy", mmap_mode="r")
        yc = np.load(p / "labels_canonical.npy", mmap_mode="r")
        yk = np.load(p / "labels_2d.npy", mmap_mode="r")
    with np.load(R / "massspecgym/inputs" / f"{setting}_val.npz") as nz:
        assert np.array_equal(ids, nz["query_ids"]) and np.array_equal(
            off, nz["offsets"]
        )
        X = np.array(X, copy=True)
        X[:, list(nz["feature_names"]).index("s_iceberg")] = nz["iceberg"]
        names = list(nz["feature_names"])
    columns = None
    if variant:
        annotation = ["s_flare", "s_iceberg", "s_jestr"]
        derived = [n for n in names if n not in annotation]
        chosen = (
            annotation
            if variant == "annotation"
            else derived
            if variant == "derived"
            else derived + ["s_" + v for v in variant.split("_")]
        )
        columns = [names.index(n) for n in chosen]
        X = X[:, columns]
    xt, yt, gt = collect(X, yc, off, fit, None, seed)
    xe, ye, ge = collect(X, yc, off, ev, None, seed)
    ke = np.concatenate([yk[off[i] : off[i + 1]] for i in ev])
    oe = np.r_[0, np.cumsum(ge)]
    assert not set(fit) & set(ev)
    assert np.isfinite(xt).all() and np.isfinite(xe).all()
    np.savez(out / "split.npz", fit_query_ids=ids[fit], selection_query_ids=ids[ev])
    budget = 200 if setting == "decoy" and alg == "lambdamart" else 1000
    meta = dict(
        setting=setting,
        algorithm=alg,
        seed=seed,
        fit_queries=len(fit),
        selection_queries=len(ev),
        max_rounds=budget,
        selection_metric="NDCG@10 with fixed query-seeded tie breaking",
        patience=30,
        test_access=False,
        feature_source=str(p),
        iceberg_inputs="ICEBERG 2.1 msg_all; observed or fixed 30 eV; no GT energy imputation",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (out / "started.json").write_text(json.dumps(meta, indent=2))
    print("START", meta, "load_seconds", time.time() - t0, flush=True)
    start = time.time()
    if alg == "lambdamart":
        import lightgbm as lgb

        params = dict(
            objective="lambdarank",
            metric="None",
            ndcg_eval_at=[10],
            learning_rate=0.03,
            num_leaves=31,
            max_depth=5,
            min_data_in_leaf=200,
            feature_fraction=0.7,
            bagging_fraction=0.8,
            bagging_freq=5,
            lambda_l2=1.0,
            verbose=-1,
            random_state=seed,
            num_threads=threads,
        )
        if setting in ["mass", "formula"]:
            params.update(bagging_seed=seed, feature_fraction_seed=seed)
        # Fixed per-query tie breaking matches retrieval evaluation and does not use test data.
        width = int(ge.max())
        col = np.arange(width)[None, :]
        valid = col < ge[:, None]
        ix = oe[:-1, None] + col
        ix = np.minimum(ix, len(ye) - 1)
        jitter = np.zeros(valid.shape, dtype=float)
        for j, g in enumerate(ge):
            jitter[j, :g] = (
                np.random.default_rng(int(ids[ev[j]]) * 13 + 7).random(g) * 1e-9
            )
        gains = np.where(valid, ye[ix], 0)
        discount = 1 / np.log2(np.arange(10) + 2)
        ideal = np.array([discount[: min(int(v), 10)].sum() for v in gains.sum(1)])

        def heldout_ndcg(predictions, dataset):
            values = np.where(valid, predictions[ix].astype(float) + jitter, -np.inf)
            order = np.argsort(values, axis=1)[:, -10:][:, ::-1]
            top = np.take_along_axis(gains, order, axis=1)
            return (
                "ndcg10_tiebroken",
                float(
                    np.mean(
                        np.divide(
                            top @ discount,
                            ideal,
                            out=np.ones(len(ideal)),
                            where=ideal > 0,
                        )
                    )
                ),
                True,
            )

        history = {}
        model = lgb.train(
            params,
            lgb.Dataset(xt, yt, group=gt),
            num_boost_round=budget,
            valid_sets=[lgb.Dataset(xe, ye, group=ge)],
            valid_names=["heldout"],
            feval=heldout_ndcg,
            callbacks=[
                lgb.early_stopping(30, first_metric_only=True),
                lgb.record_evaluation(history),
                lgb.log_evaluation(50),
            ],
        )
        best = model.best_iteration
        score = model.predict(xe, num_threads=threads)
        model.save_model(str(out / "model.txt"))
        bestmetric = history["heldout"]["ndcg10_tiebroken"][best - 1]
        ran = len(history["heldout"]["ndcg10_tiebroken"])
    elif alg == "yetirank":
        import catboost as cb

        params = dict(
            iterations=budget,
            depth=6,
            learning_rate=0.05,
            loss_function="YetiRank",
            random_seed=seed,
            verbose=50,
            thread_count=threads,
            allow_writing_files=False,
            eval_metric="NDCG:top=10;type=Exp",
            use_best_model=True,
            od_type="Iter",
            od_wait=30,
        )
        model = cb.CatBoostRanker(**params)
        model.fit(
            cb.Pool(
                xt, label=yt.astype(float), group_id=np.repeat(np.arange(len(gt)), gt)
            ),
            eval_set=cb.Pool(
                xe, label=ye.astype(float), group_id=np.repeat(np.arange(len(ge)), ge)
            ),
        )
        best = model.tree_count_
        score = model.predict(xe)
        model.save_model(str(out / "model.cbm"))
        history = model.get_evals_result()
        metric = next(k for k in history["validation"] if k.startswith("NDCG"))
        bestmetric = history["validation"][metric][best - 1]
        ran = len(history["validation"][metric])
    else:
        import torch
        from torch import nn

        torch.set_num_threads(1)
        torch.manual_seed(seed)
        mu = xt.mean(0)
        sd = xt.std(0) + (1e-8 if setting in ["mass", "decoy"] else 1e-6)
        xn = (xt - mu) / sd
        en = (xe - mu) / sd
        bounds = np.r_[0, np.cumsum(gt)]
        model = nn.Sequential(
            nn.Linear(xt.shape[1], 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        bestmetric = -1
        history = {"heldout_ndcg10": []}
        best = 0
        params = {"epochs": 5, "learning_rate": 0.001, "hidden": [64, 64]}

        def predict_mlp(values):
            model.eval()
            with torch.no_grad():
                return np.concatenate(
                    [
                        model(
                            torch.as_tensor(values[i : i + 65536], dtype=torch.float32)
                        )
                        .squeeze(1)
                        .numpy()
                        for i in range(0, len(values), 65536)
                    ]
                )

        for epoch in range(1, 6):
            model.train()
            order = (
                np.arange(len(gt))
                if setting in ["mass", "decoy"]
                else np.random.RandomState(seed * 1000 + epoch).permutation(len(gt))
            )
            for i in order:
                a, b = bounds[i : i + 2]
                target = torch.as_tensor(yt[a:b], dtype=torch.float32)
                if not target.sum():
                    continue
                if setting not in ["mass", "decoy"]:
                    target = target / (target.sum() + 1e-9)
                sc = model(torch.as_tensor(xn[a:b])).squeeze(1)
                loss = -(target * torch.log_softmax(sc, 0)).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            ep_score = predict_mlp(en)
            vals = []
            for a, b in zip(oe[:-1], oe[1:]):
                order = np.argsort(-ep_score[a:b], kind="stable")[:10]
                gain = ye[a:b][order]
                discount = 1 / np.log2(np.arange(len(order)) + 2)
                ideal = discount[: min(int(ye[a:b].sum()), len(order))].sum()
                vals.append(float(np.dot(gain, discount) / ideal) if ideal else 1.0)
            metric = float(np.mean(vals))
            history["heldout_ndcg10"].append(metric)
            print("epoch", epoch, "ndcg10", metric, flush=True)
            if metric > bestmetric:
                bestmetric = metric
                best = epoch
                torch.save(model.state_dict(), out / "model.pt")
        model.load_state_dict(torch.load(out / "model.pt", map_location="cpu"))
        score = predict_mlp(en)
        ran = 5
        np.savez(out / "normalization.npz", mean=mu, std=sd)
    rc, rr = rank_metrics(score, oe, ids[ev], ye, ke, 7)
    meta.update(
        best_iteration=int(best),
        evaluated_iterations=ran,
        best_ndcg10=float(bestmetric),
        fit_seconds=time.time() - start,
        total_seconds=time.time() - t0,
        heldout_hit1=float(np.mean(rr <= 1) * 100),
        heldout_hit5=float(np.mean(rr <= 5) * 100),
        heldout_hit20=float(np.mean(rr <= 20) * 100),
        parameters=params,
    )
    np.savez_compressed(
        out / "heldout_predictions.npz",
        scores=score,
        offsets=oe,
        query_ids=ids[ev],
        rank_2d=rr,
    )
    (out / "history.json").write_text(json.dumps(history))
    (out / "result.json").write_text(json.dumps(meta, indent=2))
    print("DONE", json.dumps(meta), flush=True)

    # The chosen checkpoint is fixed before reading any test features.
    A = R / "features"
    testpath = {
        "mass": R
        / "features/massspecgym/mass/test/features.npz",
        "formula": A / "massspecgym/formula/test.npz",
        "decoy": A / "massspecgym/decoy/test/features.npz",
    }[setting]
    with np.load(testpath) as z:
        tx = z["X"]
        to = z["offsets"]
        tids = z["original_query_ids"]
        ty = z["labels_canonical"]
        tk = z["candidate_keys"]
        tr = z["reference_keys"]
        tsm = z["candidate_smiles"]
        rsm = z["reference_smiles"]
    with np.load(R / "massspecgym/inputs" / f"{setting}_test.npz") as nz:
        assert np.array_equal(tids, nz["query_ids"]) and np.array_equal(
            to, nz["offsets"]
        )
        tx[:, list(nz["feature_names"]).index("s_iceberg")] = nz["iceberg"]
    if columns is not None:
        tx = tx[:, columns]
    tk_label = tk == np.repeat(tr, np.diff(to))
    assert np.isfinite(tx).all()
    if alg == "lambdamart":
        pred = model.predict(tx, num_threads=threads).astype(np.float32)
    elif alg == "yetirank":
        pred = model.predict(tx, thread_count=threads).astype(np.float32)
    else:
        pred = predict_mlp((tx - mu) / sd).astype(np.float32)
    rc, rr = rank_metrics(pred, to, tids, ty, tk_label, 7)
    top = []
    for i, (a, b) in enumerate(zip(to[:-1], to[1:])):
        jitter = np.random.default_rng(int(tids[i]) * 13 + 7).random(b - a) * 1e-9
        top.append(tsm[a + np.argmax(pred[a:b].astype(float) + jitter)])
    np.savez_compressed(
        out / "test_predictions.npz",
        scores=pred,
        offsets=to,
        query_ids=tids,
        rank_2d=rr,
        rank_canonical=rc,
        top1_smiles=top,
        reference_smiles=rsm,
        reference_keys=tr,
    )
    result = dict(
        meta,
        test_queries=len(tids),
        test_metrics={f"hit{k}": float(np.mean(rr <= k) * 100) for k in [1, 5, 10, 20]},
        test_mrr=float(np.mean(1 / rr) * 100),
        total_seconds=time.time() - t0,
        test_access=True,
        refit_full_validation=False,
    )
    (out / "test_result.json").write_text(json.dumps(result, indent=2))
    print(
        "TEST DONE",
        result["test_metrics"],
        "seconds",
        result["total_seconds"],
        flush=True,
    )


if __name__ == "__main__":
    main()
