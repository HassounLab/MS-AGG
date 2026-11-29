import json
import numpy as np
import pytest
from msagg.data import Candidates, cap_groups, split
from msagg.metrics import evaluate, fuse
from msagg.models import check_validation, predict, train_model
from msagg.cli import main


def fixture():
    return Candidates(np.asarray([[3., 0], [1, 2], [2, 1], [1, 0], [0, 1], [3, 2]]),
                      np.asarray([0, 3, 6]), np.asarray(["q1", "q2"]),
                      np.asarray(["A", "B", "C", "D", "E", "F"]),
                      np.asarray(["A", "Z"]), np.asarray(["f1", "f2"]))


def test_coverage_and_absent_reference():
    data = fixture()
    result = evaluate(data, data.X[:, 0])
    assert result["all_queries"]["hit@1"] == 50
    assert result["reference_present_queries"]["hit@1"] == 100
    assert result["n_reference_present"] == 1
    assert result["per_query"][1]["rank"] is None
    with pytest.raises(ValueError, match="absent"): data.labels(True)


def test_ties_do_not_depend_on_candidate_order():
    data = fixture()
    baseline = evaluate(data, np.ones(6), seed=42)
    perm = np.asarray([2, 0, 1, 5, 4, 3])
    reordered = Candidates(data.X[perm], data.offsets, data.query_ids, data.candidate_keys[perm],
                           data.reference_keys, data.feature_names)
    assert baseline == evaluate(reordered, np.ones(6), seed=42)


def test_molecule_split_and_positive_retention():
    data = fixture()
    data.reference_keys[:] = ["A", "D"]
    train, valid = split(data, 0.5, 7, "molecule")
    assert not set(train.reference_keys) & set(valid.reference_keys)
    capped = cap_groups(data, 1, 42)
    assert capped.labels(True).tolist() == [1, 1]
    assert data.X.shape == (6, 2)  # training cap never mutates evaluation pools
    data.reference_keys[:] = "A"
    with pytest.raises(ValueError, match="two distinct"): split(data, 0.5, 7, "molecule")


def test_missing_values_and_invalid_scores():
    data = fixture()
    data.X[:, 1] = np.nan
    for method in ["zmean", "rrf", "borda"]:
        assert np.isfinite(fuse(data, method)).all()
    with pytest.raises(ValueError, match="finite"): evaluate(data, np.full(6, np.nan))


def test_prediction_file_cannot_be_reused_for_another_dataset(tmp_path):
    data = fixture()
    first, second, scores = tmp_path / "a.npz", tmp_path / "b.npz", tmp_path / "scores.npz"
    data.save(first)
    main(["fuse", "--data", str(first), "--method", "zmean", "--output", str(scores)])
    data.X[0, 0] += 1
    data.save(second)
    with pytest.raises(ValueError, match="different dataset"):
        main(["evaluate", "--data", str(second), "--scores", str(scores), "--output", str(tmp_path / "bad.json")])


@pytest.mark.parametrize("algorithm,dependency,parameters", [
    ("lambdamart", "lightgbm", {"n_estimators": 4, "min_child_samples": 1, "num_leaves": 3, "n_jobs": 1, "verbosity": -1}),
    ("yetirank", "catboost", {"iterations": 4, "depth": 2, "thread_count": 1}),
    ("mlp", "torch", {"epochs": 2, "learning_rate": .01, "hidden_units": 4, "threads": 1}),
])
def test_model_save_load_feature_order_and_predictions(tmp_path, algorithm, dependency, parameters):
    pytest.importorskip(dependency)
    data = fixture()
    data.reference_keys[:] = ["A", "F"]
    output = tmp_path / algorithm
    config = {"algorithm": algorithm, "seed": 42, "parameters": parameters}
    meta = train_model(data, config, output)
    scores = predict(data, output)
    assert scores.shape == (6,) and np.isfinite(scores).all()
    reversed_columns = data.select_features(["f2", "f1"])
    np.testing.assert_allclose(predict(reversed_columns, output), scores)
    assert meta["fitting_queries"] == 2
    assert json.loads((output / "model.json").read_text())["config"] == config
    with pytest.raises(FileExistsError): train_model(data, config, output)
    artifact = output / next(iter(meta["model_file_hashes"]))
    with artifact.open("ab") as stream: stream.write(b"modified")
    with pytest.raises(ValueError, match="checksum"): predict(data, output)


def test_reject_validation_leakage():
    data = fixture()
    data.reference_keys[:] = ["A", "F"]
    with pytest.raises(ValueError, match="query IDs"): check_validation(data, data)
    duplicate = Candidates(data.X, data.offsets, np.asarray(["other1", "other2"]),
                           data.candidate_keys, data.reference_keys, data.feature_names)
    with pytest.raises(ValueError, match="molecules"): check_validation(data, duplicate)


def test_reject_zero_training_budget(tmp_path):
    with pytest.raises(ValueError, match="positive integer"):
        train_model(fixture(), {"algorithm": "mlp", "seed": 0, "parameters": {"epochs": 0}}, tmp_path / "bad")


@pytest.mark.parametrize("algorithm,dependency,parameters", [
    ("lambdamart", "lightgbm", {"n_estimators": 8, "min_child_samples": 1, "num_leaves": 3, "n_jobs": 1, "verbosity": -1}),
    ("yetirank", "catboost", {"iterations": 8, "depth": 2, "thread_count": 1}),
])
def test_explicit_early_stopping(tmp_path, algorithm, dependency, parameters):
    pytest.importorskip(dependency)
    data = fixture()
    data.reference_keys[:] = ["A", "F"]
    training, validation = data.subset([0]), data.subset([1])
    config = {"algorithm": algorithm, "seed": 1, "early_stopping_rounds": 2, "parameters": parameters}
    with pytest.raises(ValueError, match="explicit validation"):
        train_model(training, config, tmp_path / "missing")
    meta = train_model(training, config, tmp_path / "valid", validation)
    assert 1 <= meta["fitted_iterations"] <= 8
    assert np.isfinite(predict(validation, tmp_path / "valid")).all()


def test_mlp_missing_value_normalization_uses_fitting_data(tmp_path):
    pytest.importorskip("torch")
    data = fixture()
    data.reference_keys[:] = ["A", "F"]
    train = data.subset([0])
    train.X[:, 1] = np.nan
    config = {"algorithm": "mlp", "seed": 0,
              "parameters": {"epochs": 1, "learning_rate": .01, "hidden_units": 4}}
    train_model(train, config, tmp_path / "model", data.subset([1]))
    with np.load(tmp_path / "model" / "normalization.npz") as f:
        np.testing.assert_allclose(f["mean"], [2., 0.])
    assert np.isfinite(predict(data, tmp_path / "model")).all()
