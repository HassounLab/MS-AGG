"""Select a model family by held-out Hit@1 of the mean candidate scores."""
import argparse
import json
from pathlib import Path
import numpy as np
from .data import Candidates, sha256
from .metrics import evaluate
from .models import predict, write_json


FAMILY_ORDER = ('lambdamart', 'yetirank', 'mlp', 'pairwise')


def select(data_path, candidates, output, tie_seed=0):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if not candidates:
        raise ValueError('At least one model family is required')
    data = Candidates.load(data_path)
    fingerprint = sha256(data_path)
    reports = {}
    priority = {}
    for name, runs in sorted(candidates.items()):
        if not runs or len(set(map(str, runs))) != len(runs):
            raise ValueError('Each family requires distinct fitted runs')
        values = []
        score_sum = np.zeros(len(data.X), dtype=np.float64)
        algorithms = set()
        for run in runs:
            metadata = json.loads((Path(run)/'model.json').read_text())
            if metadata['input_hashes'].get('validation_data') != fingerprint:
                raise ValueError('Selection data must match the validation input recorded during training')
            if metadata['algorithm'] not in FAMILY_ORDER:
                raise ValueError(f"Ineligible MS-AGG ranker: {metadata['algorithm']}")
            algorithms.add(metadata['algorithm'])
            scores = predict(data, run)
            values.append(evaluate(data, scores, tie_seed)['all_queries']['hit@1'])
            score_sum += scores
        if len(algorithms) != 1:
            raise ValueError(f'Family {name} contains multiple algorithms')
        priority[name] = FAMILY_ORDER.index(algorithms.pop())
        ensemble = evaluate(data, score_sum / len(runs), tie_seed)['all_queries']['hit@1']
        reports[name] = {'ensemble_validation_hit1': ensemble, 'heldout_hit1_per_run': values, 'heldout_hit1_mean': float(np.mean(values))}
    winner = max(reports, key=lambda name: (
        reports[name]['ensemble_validation_hit1'], reports[name]['heldout_hit1_mean'], -priority[name]
    ))
    result = {'selected_family': winner, 'metric': 'held-out Hit@1 of mean candidate scores', 'reports': reports,
              'selection_data_sha256': fingerprint, 'test_data_accessed': False,
              'family_tie_rule': 'mean per-run Hit@1, then ' + ', '.join(FAMILY_ORDER), 'tie_seed': tie_seed}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, required=True, help='JSON mapping family names to model directories')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    select(args.data, json.loads(args.candidates.read_text()), args.output)


if __name__ == '__main__':
    main()
