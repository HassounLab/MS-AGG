"""Native model persistence and explicit per-query training configurations.

This portable implementation is not a claim of bitwise reproduction of legacy runs.
"""
import importlib.metadata
import json
from pathlib import Path
import numpy as np
from . import __version__
from .data import cap_groups, sha256


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check_validation(train, validation, allow_molecule_overlap=False):
    if list(train.feature_names) != list(validation.feature_names):
        raise ValueError("Fitting and validation feature orders differ")
    if set(train.query_ids) & set(validation.query_ids):
        raise ValueError("Fitting and validation query IDs overlap")
    if not allow_molecule_overlap and set(train.reference_keys) & set(validation.reference_keys):
        raise ValueError("Fitting and validation molecules overlap; choose a molecule split or explicitly document the exception")
    validation.labels(require_reference=True)


def neural_net(width, hidden):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                         nn.ReLU(), nn.Linear(hidden, 1))


def train_model(data, config, output, validation=None, input_hashes=None):
    output = Path(output)
    if output.exists(): raise FileExistsError(f"Run directory already exists: {output}")
    algorithm = config["algorithm"]
    if algorithm not in {"pointwise", "pairwise", "lambdamart", "yetirank", "mlp"}: raise ValueError("Unknown algorithm")
    seed, params = config["seed"], dict(config["parameters"])
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    budget = {"lambdamart": "n_estimators", "yetirank": "iterations", "mlp": "epochs", "pointwise": "max_iter", "pairwise": "max_iter"}[algorithm]
    if budget not in params or type(params[budget]) is not int or params[budget] <= 0:
        raise ValueError(f"Specify a positive integer {budget}")
    features = config.get("features", data.feature_names.tolist())
    data = data.select_features(features)
    data.labels(require_reference=True)
    if validation is not None:
        validation = validation.select_features(features)
        check_validation(data, validation, config.get("allow_validation_molecule_overlap", False))
    stopping = config.get("early_stopping_rounds", 0)
    if type(stopping) is not int or stopping < 0:
        raise ValueError("Early-stopping rounds must be a nonnegative integer")
    if stopping and validation is None: raise ValueError("Early stopping requires an explicit validation set")
    cap = config.get("group_cap")
    if algorithm in {"mlp", "pointwise", "pairwise"} and (cap is not None or stopping):
        raise ValueError("This algorithm uses complete groups and a fixed budget; group caps/early stopping are not implemented")
    original_rows = len(data.X)
    fitting = cap_groups(data, cap, seed)
    y, groups = fitting.labels(True), np.diff(fitting.offsets)
    if validation is not None and cap is not None:
        evaluation = cap_groups(validation, cap, seed)
    else:
        evaluation = validation
    versions = {}
    for name in ["numpy", "scikit-learn", "lightgbm", "catboost", "torch"]:
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    meta = {"msagg_version": __version__, "config": config, "features": features,
            "algorithm": algorithm, "fitting_queries": len(data.query_ids),
            "rows_before_group_cap": original_rows, "fitting_rows": len(fitting.X),
            "validation_queries": 0 if validation is None else len(validation.query_ids),
            "input_hashes": input_hashes or {}, "dependency_versions": versions,
            "source_hashes": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")}}
    if algorithm in {"pointwise", "pairwise"}:
        from sklearn.linear_model import LogisticRegression
        if not np.isfinite(fitting.X).all():
            raise ValueError("Linear training requires finite features")
        mu = fitting.X.mean(axis=0)
        scale = fitting.X.std(axis=0)
        scale[scale < 1e-12] = 1
        x = (fitting.X - mu) / scale
        params.setdefault("C", 1.0)
        params.setdefault("tol", 1e-4)
        max_negative_pairs = params.pop("max_negative_pairs", 64)
        if type(max_negative_pairs) is not int or max_negative_pairs <= 0:
            raise ValueError("max_negative_pairs must be a positive integer")
        if algorithm == "pairwise":
            rng = np.random.default_rng(seed)
            pairs = []
            for a, b in fitting.groups():
                positive = np.flatnonzero(y[a:b] > 0)
                negative = np.flatnonzero(y[a:b] == 0)
                if len(positive) and len(negative):
                    chosen = rng.choice(negative, min(max_negative_pairs, len(negative)), replace=False)
                    pairs.append(x[a + positive[0]] - x[a + chosen])
            if not pairs:
                raise ValueError("Pairwise training requires queries with positive and negative candidates")
            differences = np.concatenate(pairs)
            x = np.concatenate([differences, -differences])
            targets = np.r_[np.ones(len(differences)), np.zeros(len(differences))]
            meta["sampled_pairs"] = len(differences)
            meta["max_negative_pairs_per_query"] = max_negative_pairs
        else:
            targets = y
        model = LogisticRegression(**params, solver="lbfgs", random_state=seed,
                                   class_weight="balanced" if algorithm == "pointwise" else None,
                                   fit_intercept=algorithm == "pointwise")
        model.fit(x, targets)
        meta["fitted_iterations"] = int(model.n_iter_[0])
        meta["converged_before_budget"] = bool(model.n_iter_[0] < params["max_iter"])
        output.mkdir(parents=True)
        np.savez_compressed(output / "linear.npz", coef=model.coef_, intercept=model.intercept_,
                            mean=mu, scale=scale)
    elif algorithm == "lambdamart":
        import lightgbm as lgb
        if "n_estimators" not in params: raise ValueError("Specify n_estimators explicitly")
        model = lgb.LGBMRanker(**params, objective="lambdarank", random_state=seed,
                              bagging_seed=seed, feature_fraction_seed=seed)
        kwargs = {}
        if stopping:
            kwargs = {"eval_set": [(evaluation.X, evaluation.labels(True))],
                      "eval_group": [np.diff(evaluation.offsets)],
                      "callbacks": [lgb.early_stopping(stopping, verbose=False)]}
        model.fit(fitting.X, y, group=groups, **kwargs)
        meta["fitted_iterations"] = model.booster_.current_iteration()
        output.mkdir(parents=True)
        model.booster_.save_model(str(output / "model.txt"))
    elif algorithm == "yetirank":
        import catboost as cb
        if "iterations" not in params: raise ValueError("Specify iterations explicitly")
        group_ids = np.repeat(np.arange(len(groups)), groups)
        pool = cb.Pool(fitting.X, label=y, group_id=group_ids)
        model = cb.CatBoostRanker(**params, loss_function="YetiRank", random_seed=seed,
                                  use_best_model=bool(stopping), verbose=False, allow_writing_files=False)
        kwargs = {}
        if stopping:
            ev_group = np.repeat(np.arange(len(evaluation.query_ids)), np.diff(evaluation.offsets))
            kwargs = {"eval_set": cb.Pool(evaluation.X, label=evaluation.labels(True), group_id=ev_group),
                      "early_stopping_rounds": stopping}
        model.fit(pool, **kwargs)
        meta["fitted_iterations"] = model.tree_count_
        output.mkdir(parents=True)
        model.save_model(str(output / "model.cbm"))
    else:
        import torch
        required = {"epochs", "learning_rate", "hidden_units"}
        if not required <= params.keys(): raise ValueError(f"MLP requires {sorted(required)}")
        torch.manual_seed(seed)
        torch.set_num_threads(int(params.get("threads", 1)))
        x = fitting.X.astype(np.float32).copy()
        count = np.isfinite(x).sum(axis=0)
        mu = np.nansum(x, axis=0) / np.maximum(count, 1)
        x = np.where(np.isnan(x), mu, x)
        scale = x.std(axis=0) + 1e-6
        x = torch.tensor((x - mu) / scale, dtype=torch.float32)
        model = neural_net(x.shape[1], int(params["hidden_units"]))
        optimizer = torch.optim.Adam(model.parameters(), lr=float(params["learning_rate"]))
        targets = torch.tensor(y, dtype=torch.float32)
        history = []
        bounds = list(fitting.groups())
        for epoch in range(1, int(params["epochs"]) + 1):
            loss_total = 0.0
            for index in np.random.RandomState((seed * 1000 + epoch) % 2**32).permutation(len(bounds)):
                a, b = bounds[index]
                logits = model(x[a:b]).squeeze(-1)
                target = targets[a:b] / targets[a:b].sum()
                loss = -(target * torch.log_softmax(logits, dim=0)).sum()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_total += float(loss.detach())
            history.append(loss_total / len(bounds))
        meta["training_loss_by_epoch"] = history
        meta["device"] = "cpu"
        output.mkdir(parents=True)
        np.savez_compressed(output / "weights.npz", **{k: v.detach().numpy() for k, v in model.state_dict().items()})
        np.savez_compressed(output / "normalization.npz", mean=mu, scale=scale)
    meta["model_file_hashes"] = {p.name: sha256(p) for p in output.iterdir() if p.is_file()}
    write_json(output / "model.json", meta)
    return meta


def predict(data, directory):
    directory = Path(directory)
    meta = json.loads((directory / "model.json").read_text())
    for name, expected in meta["model_file_hashes"].items():
        if sha256(directory / name) != expected:
            raise ValueError(f"Model file checksum mismatch: {name}")
    x = data.select_features(meta["features"]).X
    if meta["algorithm"] in {"pointwise", "pairwise"}:
        with np.load(directory / "linear.npz", allow_pickle=False) as saved:
            score = ((x - saved["mean"]) / saved["scale"]) @ saved["coef"][0] + saved["intercept"][0]
    elif meta["algorithm"] == "lambdamart":
        import lightgbm as lgb
        score = lgb.Booster(model_file=str(directory / "model.txt")).predict(x)
    elif meta["algorithm"] == "yetirank":
        import catboost as cb
        model = cb.CatBoostRanker()
        model.load_model(str(directory / "model.cbm"))
        score = model.predict(x)
    elif meta["algorithm"] == "mlp":
        import torch
        config = meta["config"]["parameters"]
        model = neural_net(x.shape[1], int(config["hidden_units"]))
        with np.load(directory / "weights.npz", allow_pickle=False) as weights:
            model.load_state_dict({k: torch.tensor(weights[k]) for k in weights.files})
        with np.load(directory / "normalization.npz", allow_pickle=False) as norm:
            x = (np.where(np.isnan(x), norm["mean"], x) - norm["mean"]) / norm["scale"]
        model.eval()
        with torch.no_grad():
            score = np.concatenate([model(torch.tensor(x[a:a+65536], dtype=torch.float32)).squeeze(-1).numpy()
                                    for a in range(0, len(x), 65536)])
    else:
        raise ValueError("Unknown saved model algorithm")
    score = np.asarray(score, dtype=float)
    if score.shape != (len(data.X),) or not np.isfinite(score).all():
        raise ValueError("Model produced invalid scores")
    return score
