#!/usr/bin/env python3
"""Freeze the exact feature assembly used by EXP 257 into pickle-free matrices.

Only use a trusted legacy experiment directory. This preserves candidate order,
canonical-SMILES training labels, feature dtype, and the historical query indices.
It does not assert that a new fit will reproduce the historical floating-point scores.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import numpy as np
from rdkit import Chem, RDLogger


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiments', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    source = args.experiments / 'mol_nn/exp229_lambdamart_lean.py'
    spec = importlib.util.spec_from_file_location('legacy_feature_assembly', source)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    original_root = legacy.NN
    for key, value in list(vars(legacy).items()):
        if isinstance(value, str) and value.startswith(original_root):
            setattr(legacy, key, str(args.experiments) + value[len(original_root):])
    input_files = sorted({Path(v) for v in vars(legacy).values()
                          if isinstance(v, str) and v.endswith('.pkl')})
    manifest = {'purpose': 'New frozen replay of documented EXP 257 configuration',
                'feature_assembly_sha256': digest(source),
                'script_sha256': digest(__file__), 'inputs': {}, 'datasets': {}}
    shutil.copy2(source, args.output / 'legacy_feature_assembly.py')
    for f in input_files:
        manifest['inputs'][str(f.relative_to(args.experiments))] = {
            'sha256': digest(f), 'bytes': f.stat().st_size}
    RDLogger.DisableLog('rdApp.*')
    keys = {}
    def key(smiles):
        if smiles not in keys:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None: raise ValueError('Invalid candidate structure in historical inputs')
            value = Chem.MolToInchiKey(mol)
            if not value: raise ValueError('Structure has no InChIKey')
            keys[smiles] = value.split('-')[0]
        return keys[smiles]
    reference_sets = {}
    feature_order = None
    for split in ['val', 'test']:
        records, lookup, names, jestr_source = legacy.load_sigs(split)
        names = [f for f in names if f != 's_mist']
        assert len(names) == 19
        if feature_order is None: feature_order = names
        assert names == feature_order
        queries = sorted(records)
        X, y, groups = legacy.build_xy(records, lookup, names, queries)
        offsets = np.r_[0, np.cumsum(groups)]
        assert all(y[a:b].sum() > 0 for a, b in zip(offsets[:-1], offsets[1:])), 'Missing fitting/reference identity'
        assert not np.isinf(X).any()
        candidates = [s for qi in queries for s in records[qi]['canons']]
        references = [records[qi]['gt_canon'] for qi in queries]
        candidate_keys = np.asarray([key(s) for s in candidates])
        reference_keys = np.asarray([key(s) for s in references])
        reference_sets[split] = set(reference_keys)
        out = args.output / f'{split}.npz'
        np.savez_compressed(out, X=X, labels_canonical=y, offsets=offsets,
            query_ids=np.asarray([f'{split}:{qi}' for qi in queries]),
            original_query_ids=np.asarray(queries), feature_names=np.asarray(names),
            candidate_keys=candidate_keys, reference_keys=reference_keys,
            candidate_smiles=np.asarray(candidates), reference_smiles=np.asarray(references))
        manifest['datasets'][split] = {
            'file': out.name, 'sha256': digest(out), 'queries': len(queries),
            'candidate_rows': len(X), 'feature_dtype': str(X.dtype), 'feature_order': names,
            'training_label_identity': 'canonical SMILES equality; preserved historical labels',
            'retrieval_identity': 'both canonical SMILES and first InChIKey block retained',
            'jestr_source_selected_by_loader': jestr_source,
            'missing_values_by_feature': dict(zip(names, np.isnan(X).sum(0).astype(int).tolist())),
        }
        print(split, manifest['datasets'][split]['queries'], 'queries;', len(X), 'candidates', flush=True)
        del X, y, records, lookup, candidates, candidate_keys
    assert not reference_sets['val'] & reference_sets['test'], 'Validation/test reference molecules overlap'
    manifest['validation_test_reference_molecule_overlap'] = 0
    (args.output / 'input_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Frozen input manifest complete', flush=True)


if __name__ == '__main__': main()
