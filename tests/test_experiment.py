import json
import numpy as np
import pytest
from msagg.data import Candidates
from msagg.experiment import main, summarize


def test_sample_sd_is_across_models_not_ensemble():
    reports = [{"n_queries": 4, "n_reference_present": 4,
                "all_queries": {"hit@1": value},
                "reference_present_queries": {"hit@1": value}} for value in [25., 75.]]
    result = summarize(reports)["all_queries"]["hit@1"]
    assert result["mean"] == 50.
    assert result["sample_sd"] == pytest.approx(np.sqrt(1250))
    assert summarize(reports[:1])["all_queries"]["hit@1"]["sample_sd"] is None


def test_multiseed_workflow_and_test_leakage_rejection(tmp_path):
    pytest.importorskip("torch")
    data = Candidates(np.asarray([[3., 1.], [1., 2.], [1., 3.], [2., 1.]]),
                      np.asarray([0, 2, 4]), np.asarray(["train-q", "test-q"]),
                      np.asarray(["A", "B", "C", "D"]),
                      np.asarray(["A", "D"]), np.asarray(["f1", "f2"]))
    training, test = tmp_path / "train.npz", tmp_path / "test.npz"
    data.subset([0]).save(training)
    data.subset([1]).save(test)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"algorithm": "mlp", "seed": 42,
        "parameters": {"epochs": 1, "learning_rate": .01, "hidden_units": 4}}))
    arguments = ["--train", str(training), "--test", str(test), "--config", str(config),
                 "--seeds", "0", "1", "--output", str(tmp_path / "run")]
    main(arguments)
    report = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert report["seeds"] == [0, 1]
    for seed in report["seeds"]:
        model = json.loads((tmp_path / "run" / f"seed_{seed}" / "model.json").read_text())
        assert model["config"]["seed"] == seed
        assert (tmp_path / "run" / f"seed_{seed}" / "scores.npz").exists()
    arguments[arguments.index("--test") + 1] = str(training)
    arguments[-1] = str(tmp_path / "leaky")
    with pytest.raises(ValueError, match="final-test query"):
        main(arguments)
    assert not (tmp_path / "leaky").exists()
