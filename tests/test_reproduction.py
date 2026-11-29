"""Check scientific audit invariants that previously allowed misleading metrics."""
import importlib
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pytest

REPRO = Path(__file__).resolve().parents[1] / "reproduction"
sys.path.insert(0, str(REPRO))


def test_paired_identical_predictions_have_no_difference():
    from reproduction.statistics.analyze_formula import paired
    result = paired([1, 0, .5], [1, 0, .5], ["a", "a", "b"], boot=40, permutations=99)
    assert result["difference_pp"] == 0
    assert result["molecule_ci95_pp"] == [0, 0]
    assert result["molecule_signflip_p"] == 1
    assert result["molecules"] == 2


def test_repeated_spectra_do_not_create_independent_sign_flips():
    from reproduction.statistics.analyze_formula import paired
    # Only one molecule: either sign has the observed absolute difference.
    result = paired(np.ones(100), np.zeros(100), ["same"] * 100,
                    boot=40, permutations=99)
    assert result["difference_pp"] == 100
    assert result["molecule_signflip_p"] == 1


def test_negative_mces_is_an_error_not_a_distance(monkeypatch):
    library = pytest.importorskip("myopic_mces")
    from reproduction.evaluation.formula_mces import solve
    monkeypatch.setattr(library, "MCES", lambda *a, **k: (0, -1, 0, 1))
    result = solve(("CC", "CCC"))
    assert "error" in result
    assert "distance" not in result


def test_mces_fallback_is_explicit_and_convention_specific(monkeypatch):
    library = pytest.importorskip("myopic_mces")
    from reproduction.evaluation.score_mces import solve
    monkeypatch.setattr(library, "MCES", lambda *a, **k: (0, -1, 0, 1))
    assert "value" not in solve((("CC", "CCC"), "unclipped"))
    record = solve((("CC", "CCC"), "spectraverse"))
    assert record["fallback"] and record["value"] == 15
    monkeypatch.setattr(library, "MCES", lambda *a, **k: (0, 19, 0, 1))
    assert solve((("CC", "CCC"), "unclipped"))["value"] == 19
    assert solve((("CC", "CCC"), "spectraverse"))["value"] == 15


def test_shard_export_preserves_candidate_multiplicity_and_values(tmp_path):
    pytest.importorskip("rdkit")
    from reproduction.data.freeze_spectraverse_features import FEATURES
    records = {
        4: {"canons": ["C", "CC", "CC"], "gt_canon": "C",
            **{f: np.array([.2, .3, .4], np.float32) for f in FEATURES}},
        9: {"canons": ["CCC", "CC"], "gt_canon": "CC",
            **{f: np.array([.5, .6], np.float32) for f in FEATURES}},
    }
    source = tmp_path / "trusted.pkl"
    source.write_bytes(pickle.dumps(records))
    dest = tmp_path / "export"
    subprocess.run([sys.executable, "-m", "reproduction.data.freeze_spectraverse_features",
                    "--input", str(source), "--output", str(dest),
                    "--queries-per-shard", "1"], check=True, capture_output=True)
    with np.load(dest / "structures.npz", allow_pickle=False) as z:
        structures = z["smiles"]
    with np.load(dest / "shard_0000.npz", allow_pickle=False) as z:
        assert structures[z["candidate_structure_ids"]].tolist() == ["C", "CC", "CC"]
        np.testing.assert_array_equal(z["X"][:, 0], records[4][FEATURES[0]])
        assert z["labels_canonical"].tolist() == [1, 0, 0]
    import json
    manifest = json.loads((dest / "manifest.json").read_text())
    assert manifest["queries_with_2d_duplicates"] == 1
    assert manifest["queries_without_2d_reference"] == 0


def test_transfer_reads_shards_and_preserves_canonical_ranks(tmp_path):
    import json
    import numpy as np
    import pytest
    pytest.importorskip("lightgbm")
    from reproduction.training.transfer import FEATURES, evaluate, training_matrix

    # Shuffle the feature columns and put the canonical match second in each pool.
    names = list(reversed(FEATURES))
    matrix = np.zeros((6, len(names)), dtype=np.float32)
    matrix[:, names.index(FEATURES[0])] = [1, 2, 0, 0, 1, 2]
    shard = tmp_path / "pool.npz"
    np.savez(shard, X=matrix, feature_names=names, labels_canonical=[0, 1, 0, 0, 1, 0],
             offsets=[0, 3, 6], original_query_ids=[1, 2])
    (tmp_path / "manifest.json").write_text(json.dumps({"shards": [{"file": shard.name}]}))
    x, y, sizes = training_matrix(tmp_path, cap=2)
    assert sizes.tolist() == [2, 2] and y.sum() == 2
    assert x[y == 1, 0].tolist() == [2, 1]

    class Model:
        def predict(self, features, num_threads):
            return features[:, 0]

    report = evaluate({"model": Model()}, tmp_path)["model"]
    assert report["n"] == 2 and report["h1"] == 50 and report["mrr"] == 75
