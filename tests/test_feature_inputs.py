import numpy as np
import pytest
from msagg.features.spectra import read_mgf, prepare_peaks, metadata_vector


def test_mgf_reference_structure_is_not_an_inference_input(tmp_path):
    p = tmp_path / "spectra.mgf"
    p.write_text(
        "BEGIN IONS\nNAME=q1\nFOLD=test\nPRECURSOR_MZ=123\nSMILES=CCO\nFORMULA=C2H6O\n10 1\n20 5\nEND IONS\n"
    )
    s = next(read_mgf(p, "test"))
    assert "smiles" not in s
    _, mask = prepare_peaks(s)
    # Explicit predicted formula takes precedence over the MGF formula.
    mass = metadata_vector(s, mask, "massspecgym", "CH4")
    sv = metadata_vector(s, mask, "spectraverse", "CH4")
    np.testing.assert_allclose(mass[3:], sv[3:] / 50)
    assert mass[3] == np.float32(1 / 50)
    assert mass[6] == 0


def test_peak_selection_retains_order_and_padding():
    s = dict(mz=np.array([30, 10, 20]), intensity=np.array([3, 1, 2]))
    peaks, mask = prepare_peaks(s, 2)
    np.testing.assert_array_equal(peaks, [[20, 2], [30, 3]])
    np.testing.assert_array_equal(mask, [1, 1])


def test_incomplete_mgf_is_not_silently_accepted(tmp_path):
    p = tmp_path / "bad.mgf"
    p.write_text("BEGIN IONS\nNAME=q\n10 1\n")
    with pytest.raises(ValueError, match="Unterminated"):
        list(read_mgf(p))


def test_neighborhood_features_preserve_candidate_order():
    pytest.importorskip("torch")
    pytest.importorskip("rdkit")
    from msagg.features.neighborhoods import score_candidates, FEATURES

    rng = np.random.default_rng(42)
    candidates = {
        k: rng.integers(0, 2, (3, 8)).astype("float32")
        for k in ["r3", "r2", "av", "ap", "r24"]
    }
    pred = {k: rng.random(8).astype("float32") for k in ["r3", "r2", "av", "ap"]}
    emb = rng.random(4).astype("float32")
    library = dict(
        train_r24=rng.integers(0, 2, (30, 8)).astype("float32"),
        train_embeddings=rng.random((30, 4)).astype("float32"),
        train_molecule_ids=np.arange(30),
        train_representatives=np.arange(30),
    )
    neighbors = tuple(
        rng.integers(0, 2, (100, 8)).astype("float32") for _ in range(3)
    ) + (rng.random(100).astype("float32"),)
    a = score_candidates(candidates, pred, emb, library, neighbors)
    order = [2, 0, 1]
    b = score_candidates(
        {k: v[order] for k, v in candidates.items()}, pred, emb, library, neighbors
    )
    assert a.shape == (3, len(FEATURES)) and np.isfinite(a).all()
    np.testing.assert_allclose(b, a[order], rtol=1e-6, atol=1e-6)


def test_external_scores_align_by_identity_not_row_order(tmp_path):
    import json
    from msagg.features.attach_scores import attach

    candidates = tmp_path / "candidates.jsonl"
    scores = tmp_path / "scores.jsonl"
    output = tmp_path / "aligned.jsonl"
    candidates.write_text(
        json.dumps({"query_id": "q", "canons": ["CCO", "COC"]}) + "\n"
    )
    scores.write_text(
        json.dumps({"query_id": "q", "canons": ["COC", "CCO"], "scores": [0.1, 0.9]})
        + "\n"
    )
    attach(candidates, {"s_jestr": scores}, output)
    assert json.loads(output.read_text())["annotation_scores"]["s_jestr"] == [0.9, 0.1]
    scores.write_text(
        json.dumps({"query_id": "q", "canons": ["COC"], "scores": [0.1]}) + "\n"
    )
    import pytest

    with pytest.raises(ValueError, match="Missing 1"):
        attach(candidates, {"s_jestr": scores}, tmp_path / "missing.jsonl")
