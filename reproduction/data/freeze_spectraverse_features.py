#!/usr/bin/env python3
"""Export trusted SV feature caches into portable, dictionary-indexed NPZ shards.

Preserve every candidate, its order, feature values, and canonical training label.
Do not deduplicate, impute, or reattach scores during release preparation.
"""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
from reproduction.common import digest, write

FEATURES = ['s_r3','s_r2','s_av','s_ap','pn_msn','pn_msn_spec',
    's_anchor_max','s_anchor_posw','nn_max_K10','nn_max_K30','nn_max_K100',
    'nn_mean_K100','joint_spec_max','joint_mol_max','joint_mol_wmean',
    'joint_mol_top3','s_flare','s_jestr']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--queries-per-shard', type=int, default=256)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source_hash = digest(args.input)
    records = pickle.load(args.input.open('rb'))
    queries = sorted(records)
    structures = sorted({s for d in records.values() for s in d['canons']} |
                        {d['gt_canon'] for d in records.values()})
    index = {s:i for i,s in enumerate(structures)}
    RDLogger.DisableLog('rdApp.*')
    keys = []
    for i, s in enumerate(structures):
        mol = Chem.MolFromSmiles(s)
        if mol is None: raise ValueError('Invalid structure in cached candidates')
        key = Chem.MolToInchiKey(mol)
        if not key: raise ValueError('No InChIKey for cached candidate')
        keys.append(key.split('-')[0])
        if (i + 1) % 100000 == 0: print(i + 1, '/', len(structures), 'identities', flush=True)
    structures_path = args.output / 'structures.npz'
    np.savez_compressed(structures_path, smiles=np.asarray(structures), keys_2d=np.asarray(keys))
    reference_keys = np.array([keys[index[records[q]['gt_canon']]] for q in queries])
    manifest = {'schema':'msagg-dictionary-shards-v1', 'source_file':args.input.name,
        'source_sha256':source_hash, 'script_sha256':digest(__file__),
        'features':FEATURES, 'queries':len(queries), 'unique_canonical_structures':len(structures),
        'reference_molecules':len(set(reference_keys)), 'structures_sha256':digest(structures_path),
        'candidate_order':'unchanged', 'deduplication':'none during export',
        'shards':[], 'candidate_rows':0, 'queries_with_canonical_duplicates':0,
        'queries_with_2d_duplicates':0, 'queries_without_2d_reference':0,
        'missing_by_feature':{f:0 for f in FEATURES}}
    sizes = []
    for start in range(0,len(queries),args.queries_per_shard):
        qq=queries[start:start+args.queries_per_shard]
        arrays=[]; labels=[]; cand_ids=[]; ref_ids=[]; offsets=[0]
        for qi in qq:
            d=records[qi];cs=d['canons'];gt=d['gt_canon']
            x=np.column_stack([np.asarray(d[f],np.float32) for f in FEATURES])
            assert x.shape==(len(cs),len(FEATURES)) and not np.isinf(x).any()
            ids=np.array([index[c] for c in cs],dtype=np.int32)
            arrays.append(x);cand_ids.append(ids);ref_ids.append(index[gt])
            labels.append(np.array([c==gt for c in cs],dtype=np.int8))
            offsets.append(offsets[-1]+len(cs));sizes.append(len(cs))
            kk=[keys[i] for i in ids]
            manifest['queries_with_canonical_duplicates'] += len(set(cs)) != len(cs)
            manifest['queries_with_2d_duplicates'] += len(set(kk)) != len(kk)
            manifest['queries_without_2d_reference'] += keys[index[gt]] not in kk
        X=np.concatenate(arrays)
        out=args.output/f'shard_{start//args.queries_per_shard:04d}.npz'
        np.savez_compressed(out,X=X,labels_canonical=np.concatenate(labels),offsets=np.asarray(offsets),
            candidate_structure_ids=np.concatenate(cand_ids),reference_structure_ids=np.array(ref_ids,np.int32),
            original_query_ids=np.asarray(qq),feature_names=np.asarray(FEATURES))
        for f,n in zip(FEATURES,np.isnan(X).sum(0)):manifest['missing_by_feature'][f]+=int(n)
        manifest['candidate_rows']+=len(X)
        manifest['shards'].append({'file':out.name,'sha256':digest(out),'queries':len(qq),'rows':len(X)})
        print(out.name, len(X), 'rows', flush=True)
    manifest['pool_sizes']={'min':min(sizes),'median':float(np.median(sizes)),
        'mean':float(np.mean(sizes)),'max':max(sizes),'p99':float(np.quantile(sizes,.99))}
    np.savez_compressed(args.output/'query_references.npz',original_query_ids=np.array(queries),reference_keys=reference_keys)
    manifest['query_references_sha256']=digest(args.output/'query_references.npz')
    write(args.output/'manifest.json',manifest)
    print('Complete:',manifest['queries'],'queries;',manifest['candidate_rows'],'rows',flush=True)


if __name__=='__main__':main()
