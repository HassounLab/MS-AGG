"""Checks that repeated spectra are resampled together and stay weighted."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'reproduction'))
from reproduction.statistics.analyze_primary_msgym import paired, ranks


def test_cluster_bootstrap_is_spectrum_weighted_and_flips_whole_molecules():
    # Molecule A has three correct spectra; B has one incorrect spectrum.
    # Bootstrap draws AA, AB/BA, BB have means 1, 0.5, -1 (not 1, 0, -1).
    row, draws = paired([1, 1, 1, 0], [0, 0, 0, 1], ['a', 'a', 'a', 'b'],
                        seed=7, boot=200, permutations=1000)
    assert row['difference_pp'] == 50
    assert set(draws['molecule_bootstrap_pp']) == {-100, 50, 100}
    assert set(draws['molecule_signflip_null_pp']) == {-100, -50, 50, 100}
    assert row['molecule_signflip_p'] == 1


def test_identical_paired_predictions_have_zero_interval_and_p_one():
    row, draws = paired([0, .25, .75, 1], [0, .25, .75, 1], ['a', 'a', 'b', 'c'],
                        seed=9, boot=100, permutations=100)
    assert row['difference_pp'] == 0
    assert row['molecule_ci95_pp'] == [0, 0]
    assert row['molecule_signflip_p'] == 1
    assert all(np.all(v == 0) for v in draws.values())


def test_retrieval_matches_connectivity_and_uses_original_query_tie_seed():
    data = {'offsets': np.array([0, 3]), 'original_query_ids': np.array([19]),
            'candidate_keys': np.array(['reference', 'other', 'reference']),
            'reference_keys': np.array(['reference'])}
    scores = np.zeros(3)
    order = np.argsort(np.random.default_rng(19*13+7).random(3)*1e-9)[::-1]
    rank, top = ranks(data, scores)
    assert top[0] == order[0]
    assert rank[0] == np.flatnonzero(data['candidate_keys'][order] == 'reference')[0]+1
