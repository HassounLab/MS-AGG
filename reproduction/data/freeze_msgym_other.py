#!/usr/bin/env python3
"""Freeze mass/decoy inputs using the exact perseed_full feature attachments.

Only read trusted legacy pickles. Record all zero-filled attachments, preserve
candidate order, and export both training labels and 2D retrieval identities.
"""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
from reproduction.common import digest, write
from freeze_spectraverse_features import FEATURES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--setting',choices=['mass','decoy'],required=True)
    p.add_argument('--split',choices=['val','test'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mass-audit-root',type=Path,
                   help='Use the MIST-CF-corrected mass inputs from this audit directory')
    p.add_argument('--identity-source',type=Path,
                   help='Reuse candidate identities from an aligned legacy export; verify every candidate first')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    if args.mass_audit_root and args.setting!='mass':
        p.error('--mass-audit-root requires --setting mass')
    if args.identity_source and not args.mass_audit_root:
        p.error('--identity-source requires --mass-audit-root')
    manifest={'setting':args.setting,'split':args.split,'script_sha256':digest(__file__),
              'inputs':{},'zero_filled_queries':{},'candidate_order':'unchanged',
              'training_labels':'canonical SMILES equality','retrieval_identity':'first InChIKey block'}
    def read(path):
        manifest['inputs'][str(path)]={'sha256':digest(path),'bytes':path.stat().st_size}
        return pickle.load(path.open('rb'))
    if args.setting=='mass':
        if args.mass_audit_root:
            records=read(args.mass_audit_root/f'internal_sigs_mistcf_mass_{args.split}.pkl')
            provenance=json.loads((args.mass_audit_root/'provenance.json').read_text())
            manifest['formula_source']='MIST-CF predicted formula at inference'
            manifest['formula_provenance_sha256']=digest(args.mass_audit_root/'provenance.json')
            manifest['mist_cf_checkpoint_sha256']=provenance['model_files']['mist_cf_msg.ckpt']['sha256']
        else:
            records=read(args.results/f'corrmsg_internal_sigs_mass_{args.split}.pkl')
            manifest['formula_source']='historical reference formula; not valid for mass-window inference'
        external=['s_flare','s_jestr','s_iceberg']
        paths={f:((args.mass_audit_root/f's_flare_mistcf_{args.split}.pkl') if args.mass_audit_root
                  else (args.results/f'gen19_s_flare_mass_{args.split}.pkl')) if f=='s_flare'
               else args.results/f'corrmsg_{f}_mass_{args.split}.pkl' for f in external}
    else:
        suffix='union_test' if args.split=='test' else 'val'
        records=read(args.results/f'corrmsg_internal_sigs_{suffix}.pkl')
        external=['s_iceberg','s_jestr','s_flare']
        paths={'s_iceberg':args.results/f'corrmsg_s_iceberg_{suffix}.pkl',
               's_jestr':args.results/f'corrmsg_s_jestr_{suffix}.pkl',
               's_flare':args.results/('gen19_s_flare_union.pkl' if args.split=='test' else 'gen19_s_flare_gen_val.pkl')}
    for feature,path in paths.items():
        obj=read(path)
        col=obj.get('s_flare') if feature=='s_flare' else next((v for v in obj.values() if isinstance(v,dict)),None)
        zeros=[]
        for qi,d in records.items():
            arr=col.get(qi) if col is not None else None;n=len(d['canons'])
            if arr is None or len(arr)!=n:
                if args.mass_audit_root:
                    raise ValueError(f'Missing corrected {feature} for query {qi}')
                arr=np.zeros(n,np.float32);zeros.append(int(qi))
            d[feature]=np.asarray(arr,np.float32)
        manifest['zero_filled_queries'][feature]=zeros
    names=FEATURES[:16]+external
    queries=sorted(records);RDLogger.DisableLog('rdApp.*')
    cache={};invalid_smiles=set()
    def key(s):
        if s not in cache:
            mol=Chem.MolFromSmiles(s)
            if mol is None:
                if not args.mass_audit_root:raise ValueError(f'Invalid structure: {s!r}')
                invalid_smiles.add(s)
                cache[s]=''
            else:
                cache[s]=Chem.MolToInchiKey(mol).split('-')[0]
        return cache[s]
    X=[];labels=[];candidates=[];references=[];offsets=[0]
    for qi in queries:
        d=records[qi];cs=d['canons'];gt=d['gt_canon']
        if args.setting=='decoy':assert cs[d['gt_pos']]==gt
        x=np.column_stack([d[f] for f in names]);assert x.shape==(len(cs),19)
        X.append(x);labels.extend(c==gt for c in cs);candidates.extend(cs)
        references.append(gt);offsets.append(offsets[-1]+len(cs))
    X=np.concatenate(X);assert not np.isinf(X).any()
    if args.identity_source:
        with np.load(args.identity_source,allow_pickle=False) as old:
            assert np.array_equal(old['candidate_smiles'],np.asarray(candidates))
            assert np.array_equal(old['reference_smiles'],np.asarray(references))
            assert np.array_equal(old['offsets'],np.asarray(offsets))
            assert np.array_equal(old['original_query_ids'],np.asarray(queries))
            candidate_keys=old['candidate_keys']
            reference_keys=old['reference_keys']
        manifest['identity_source_sha256']=digest(args.identity_source)
    else:
        candidate_keys=np.asarray([key(c) for c in candidates]);reference_keys=np.asarray([key(c) for c in references])
    assert all(reference_keys), 'Reference structures must have valid 2D identities'
    path=args.output/'features.npz'
    np.savez_compressed(path,X=X,labels_canonical=np.asarray(labels,np.int32),offsets=np.asarray(offsets),
        candidate_smiles=np.asarray(candidates),reference_smiles=np.asarray(references),
        candidate_keys=candidate_keys,reference_keys=reference_keys,feature_names=np.asarray(names),
        query_ids=np.asarray([f'{args.split}:{q}' for q in queries]),original_query_ids=np.asarray(queries))
    manifest.update(queries=len(queries),candidate_rows=len(X),feature_names=names,
        reference_molecules=len(set(reference_keys)),features_sha256=digest(path),
        missing_by_feature=dict(zip(names,np.isnan(X).sum(0).astype(int).tolist())),
        unparseable_candidate_smiles=(None if args.identity_source else len(invalid_smiles)),
        unparseable_candidate_rows=int(np.sum(candidate_keys=='')))
    write(args.output/'manifest.json',manifest)
    print(args.setting,args.split,len(queries),'queries;',len(X),'rows',flush=True)


if __name__=='__main__':main()
