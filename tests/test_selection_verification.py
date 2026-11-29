"""Selection must use declared ensemble performance and all declared seeds."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

SCRIPT=Path(__file__).resolve().parents[1]/'reproduction/training/selection/summarize_selection_verification.py'


def fixture(root):
    protocol={'seeds':[0,1,42,2024],'algorithm_order':['lambdamart','yetirank','mlp'],
              'settings':{'decoy':{}},'selection_rule':'four-seed score ensemble',
              'purpose':'synthetic verification'}
    raw=json.dumps(protocol);(root/'protocol.json').write_text(raw)
    ph=hashlib.sha256(raw.encode()).hexdigest()
    inputs=root/'inputs/decoy';inputs.mkdir(parents=True)
    (inputs/'complete.json').write_text('{}')
    input_hash=hashlib.sha256(b'{}').hexdigest()
    source_hash=hashlib.sha256(SCRIPT.with_name('run_selection_verification.py').read_bytes()).hexdigest()
    for algorithm in protocol['algorithm_order']:
        for seed in protocol['seeds']:
            p=root/'runs/decoy'/algorithm/f'seed_{seed}';p.mkdir(parents=True)
            # YetiRank wins by mean seed accuracy (75%), but loses both
            # ensemble queries due to the strongly wrong seed 0.
            # MLP has 50% for every seed and wins the ensemble comparison.
            if algorithm=='yetirank':
                scores=np.array([0.,100.,0.,100.]) if seed==0 else np.array([1.,0.,1.,0.])
                hit=0. if seed==0 else 100.
            elif algorithm=='mlp':scores=np.array([2.,0.,0.,2.]);hit=50.
            else:scores=np.array([0.,1.,0.,1.]);hit=0.
            f=p/'predictions.npz'
            np.savez_compressed(f,scores=scores,offsets=np.array([0,2,4]),original_query_ids=np.array([4,9]),
                                reference_keys=np.array(['a','b']),labels_canonical=np.array([1,0,1,0]),labels_2d=np.array([1,0,1,0]))
            m={'setting':'decoy','algorithm':algorithm,'seed':seed,'prepared_input_sha256':input_hash,'script_sha256':source_hash,'protocol_sha256':ph,'files':{'predictions.npz':hashlib.sha256(f.read_bytes()).hexdigest()},
               'metrics':{'hit1_2d':hit,'hit1_canonical':hit}}
            (p/'complete.json').write_text(json.dumps(m))


def test_selection_uses_ensemble_not_mean_seed_accuracy(tmp_path):
    fixture(tmp_path)
    subprocess.run([sys.executable,"-m","reproduction.training.selection.summarize_selection_verification",'--root',str(tmp_path)],check=True,capture_output=True,text=True)
    result=json.loads((tmp_path/'selection/complete.json').read_text())['settings']['decoy']
    assert result['selected_ranker']=='mlp'
    assert result['rankers']['yetirank']['mean_seed_hit1_2d']==75.
    assert result['rankers']['yetirank']['ensemble_hit1_2d']==0.
    assert result['rankers']['mlp']['ensemble_hit1_2d']==50.


def test_selection_refuses_partial_seed_collection(tmp_path):
    fixture(tmp_path)
    (tmp_path/'runs/decoy/yetirank/seed_2024/complete.json').unlink()
    result=subprocess.run([sys.executable,"-m","reproduction.training.selection.summarize_selection_verification",'--root',str(tmp_path)],capture_output=True,text=True)
    assert result.returncode!=0
    assert 'Incomplete declared selection fits' in result.stderr
    assert not (tmp_path/'selection').exists()


def test_selection_rejects_a_run_from_a_different_input_snapshot(tmp_path):
    fixture(tmp_path)
    p=tmp_path/'runs/decoy/lambdamart/seed_42/complete.json'
    m=json.loads(p.read_text());m['prepared_input_sha256']='different feature snapshot';p.write_text(json.dumps(m))
    result=subprocess.run([sys.executable,"-m","reproduction.training.selection.summarize_selection_verification",'--root',str(tmp_path)],capture_output=True,text=True)
    assert result.returncode!=0
    assert not (tmp_path/'selection/complete.json').exists()
