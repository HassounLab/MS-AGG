"""Refactoring must preserve the pre-refactor query-level predictions."""

import json
from pathlib import Path
import numpy as np
import pytest
from pairwise_fixture import make_artifacts
from reproduction.evaluation.predict_pairwise import run


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("manuscript")
    make_artifacts(root)
    return root


@pytest.mark.parametrize(
    "setting", ["mass", "formula", "decoy", "sv_pubchem", "sv_decoy"]
)
@pytest.mark.parametrize("seed", [0, 1, 42, 2024])
def test_query_predictions_match_pre_refactor(artifacts, setting, seed):
    expected = json.loads(
        Path(__file__).with_name("pairwise_expected.json").read_text()
    )
    actual = run(setting, seed, artifacts)["predictions"]
    for key, values in expected[f"{setting}_pair_{seed}"].items():
        np.testing.assert_array_equal(actual[key], values)
