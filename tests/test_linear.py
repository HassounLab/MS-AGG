import numpy as np
import pytest
from msagg.data import Candidates
from msagg.models import train_model, predict
from msagg.metrics import fuse


def candidates():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(400, 3))
    keys = np.array([f'c{i}' for i in range(len(x))])
    return Candidates(x, np.array([0, 100, 200, 300, 400]), np.array(['q0','q1','q2','q3']),
                      keys, keys[::100], np.array(['f0','f1','f2']))


@pytest.mark.parametrize('algorithm', ['pointwise', 'pairwise'])
def test_linear_persistence_and_fit_only_normalization(tmp_path, algorithm):
    pytest.importorskip('sklearn')
    data = candidates()
    config = {'algorithm': algorithm, 'seed': 0, 'parameters': {'C': 1, 'max_iter': 2000}}
    train_model(data, config, tmp_path/'model')
    scores = predict(data, tmp_path/'model')
    with np.load(tmp_path/'model/linear.npz') as model:
        np.testing.assert_allclose(model['mean'], data.X.mean(0), rtol=1e-6, atol=1e-7)
        expected = ((data.X-model['mean'])/model['scale']) @ model['coef'][0] + model['intercept'][0]
        # Float32 GEMV and GEMM may round differently on Accelerate/BLAS.
        np.testing.assert_allclose(scores, expected, rtol=1e-6, atol=2e-7)
    np.testing.assert_allclose(predict(data.select_features(['f2','f0','f1']), tmp_path/'model'), scores)


def test_seed_changes_pair_sampling_not_pointwise_fit(tmp_path):
    pytest.importorskip('sklearn')
    data = candidates()
    outputs = {}
    for algorithm in ['pointwise', 'pairwise']:
        for seed in [0, 1]:
            path = tmp_path/f'{algorithm}-{seed}'
            train_model(data, {'algorithm': algorithm,'seed': seed,'parameters': {'max_iter':2000,'max_negative_pairs':8}}, path)
            outputs[algorithm, seed] = predict(data, path)
    np.testing.assert_array_equal(outputs['pointwise', 0], outputs['pointwise', 1])
    assert not np.allclose(outputs['pairwise', 0], outputs['pairwise', 1])


def test_global_normalization_is_external_and_rankproduct_orders():
    data = candidates()
    with pytest.raises(ValueError, match='separate normalization'):
        fuse(data, 'global_zmean')
    expected = ((data.X-data.X.mean(0))/data.X.std(0)).mean(1)
    np.testing.assert_allclose(fuse(data, 'global_zmean', normalization_data=data), expected, rtol=1e-6, atol=1e-6)
    assert np.isfinite(fuse(data, 'rankproduct')).all()


def test_model_family_selection_rejects_unregistered_data(tmp_path):
    pytest.importorskip('sklearn')
    from msagg.data import sha256
    from msagg.selection import select
    data = candidates()
    validation = Candidates(data.X.copy(), data.offsets, np.array(['v0','v1','v2','v3']),
                            data.candidate_keys, data.reference_keys, data.feature_names)
    validation.save(tmp_path/'val.npz')
    train_model(data, {'algorithm':'pairwise','seed':0,'parameters':{'max_iter':2000},
                      'allow_validation_molecule_overlap':True}, tmp_path/'model', validation,
                {'validation_data':sha256(tmp_path/'val.npz')})
    result = select(tmp_path/'val.npz', {'pairwise':[tmp_path/'model']}, tmp_path/'selection.json')
    assert result['selected_family'] == 'pairwise' and not result['test_data_accessed']
    validation.X[0, 0] += 1
    validation.save(tmp_path/'test.npz')
    with pytest.raises(ValueError, match='validation input'):
        select(tmp_path/'test.npz', {'pairwise':[tmp_path/'model']}, tmp_path/'invalid.json')


def test_fixed_rules_use_average_feature_ranks():
    data = Candidates(np.array([[3.,0.],[3.,2.],[1.,2.]]), np.array([0,3]), np.array(['q']),
                      np.array(['a','b','c']), np.array(['a']), np.array(['x','y']))
    ranks = np.array([[1.5,3.],[1.5,1.5],[3.,1.5]])
    np.testing.assert_allclose(fuse(data, 'rankproduct'), -np.log(ranks).mean(1))
    np.testing.assert_allclose(fuse(data, 'rrf'), (1/(60+ranks)).sum(1))
    np.testing.assert_allclose(fuse(data, 'borda'), (3-ranks).sum(1))


def test_selection_ranks_mean_scores_before_averaging_hits(tmp_path, monkeypatch):
    import json
    from msagg import selection
    from msagg.data import sha256

    data = Candidates(np.ones((4, 1)), np.array([0, 2, 4]), np.array(['a', 'b']),
                      np.array(['hit', 'miss', 'hit', 'miss']), np.array(['hit', 'hit']),
                      np.array(['feature']))
    path = tmp_path/'val.npz'
    data.save(path)
    scores = {'mlp1': [3, 0, 0, 1], 'mlp2': [0, 1, 3, 0], 'pairwise': [0, 1, 3, 0]}
    families = {'mlp': [], 'pairwise': []}
    for name in scores:
        algorithm = 'mlp' if name.startswith('mlp') else name
        run = tmp_path/name
        run.mkdir()
        (run/'model.json').write_text(json.dumps({
            'algorithm': algorithm, 'input_hashes': {'validation_data': sha256(path)}
        }))
        families[algorithm].append(run)
    monkeypatch.setattr(selection, 'predict', lambda data, run: np.array(scores[run.name]))
    report = selection.select(path, families, tmp_path/'selection.json')
    assert report['selected_family'] == 'mlp'
    assert report['reports']['mlp']['heldout_hit1_mean'] == 50
    assert report['reports']['mlp']['ensemble_validation_hit1'] == 100

    (run/'model.json').write_text(json.dumps({
        'algorithm': 'pointwise', 'input_hashes': {'validation_data': sha256(path)}
    }))
    with pytest.raises(ValueError, match='Ineligible MS-AGG ranker: pointwise'):
        selection.select(path, {'linear baseline': [run]}, tmp_path/'baseline.json')
