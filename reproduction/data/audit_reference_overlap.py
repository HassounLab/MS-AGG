#!/usr/bin/env python3
"""Audit exact/near structural overlap against the actual retained test references.

Use unique canonical SMILES as the denominator, matching the manuscript's
corpus-audit definition. Record first-InChIKey-block overlap separately.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from reproduction.common import digest, write


def canonical(strings):
    out=set(); invalid=[]
    for s in set(strings):
        mol=Chem.MolFromSmiles(str(s)) if s else None
        if mol is None:invalid.append(str(s));continue
        out.add(Chem.MolToSmiles(mol,canonical=True))
    return sorted(out),invalid


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts',type=Path,required=True)
    p.add_argument('--msgym-train',type=Path,required=True)
    p.add_argument('--sv-train',type=Path,required=True)
    p.add_argument('--canopus-labels',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    RDLogger.DisableLog('rdApp.*')
    report={'script_sha256':digest(__file__),'denominator':'unique canonical test SMILES',
            'fingerprint':{'type':'Morgan','radius':2,'bits':4096,'threshold':.95},'inputs':{},'corpora':{},'tests':{},'comparisons':{}}
    corpora={}
    for name,path in [('MassSpecGym train',args.msgym_train),('Spectraverse train',args.sv_train)]:
        corpora[name],invalid=canonical(path.read_text().splitlines())
        report['inputs'][path.name]=digest(path)
        report['corpora'][name]={'unique_canonical':len(corpora[name]),'invalid_strings':invalid}
    raw=[r['smiles'] for r in csv.DictReader(args.canopus_labels.open(),delimiter='\t')]
    corpora['CANOPUS labelled'],invalid=canonical(raw)
    report['corpora']['CANOPUS labelled']={'unique_canonical':len(corpora['CANOPUS labelled']),'invalid_strings':invalid}
    report['inputs']['CANOPUS_labels.tsv']=digest(args.canopus_labels)
    tests={}
    for name,path in [('MassSpecGym formula',args.artifacts/'formula_runs/headline/full/lambdamart/seed_0/predictions.npz'),
                      ('Spectraverse PubChem',args.artifacts/'spectraverse_predictions/mlpj_s0.npz')]:
        with np.load(path,allow_pickle=False) as z:tests[name],invalid=canonical(z['reference_smiles'])
        assert not invalid
        report['tests'][name]={'unique_canonical':len(tests[name])}
        report['inputs'][name+' predictions']=digest(path)
    all_smiles=set().union(*map(set,corpora.values()),*map(set,tests.values()))
    fps={s:AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s),2,nBits=4096) for s in all_smiles}
    keys={s:Chem.MolToInchiKey(Chem.MolFromSmiles(s)).split('-')[0] for s in all_smiles}
    for test,smiles in tests.items():
        for corpus,training in corpora.items():
            ff=[fps[s] for s in training]
            maximum=np.array([max(DataStructs.BulkTanimotoSimilarity(fps[s],ff)) for s in smiles])
            exact=np.array([s in set(training) for s in smiles])
            train_keys={keys[s] for s in training}
            exact2d=np.array([keys[s] in train_keys for s in smiles])
            row={'n_test':len(smiles),'n_corpus':len(training),'exact_count':int(exact.sum()),
                 'exact_percent':float(exact.mean()*100),'near_count':int((maximum>=.95).sum()),
                 'near_percent':float((maximum>=.95).mean()*100),'firstblock_count':int(exact2d.sum()),
                 'firstblock_percent_of_canonical_test':float(exact2d.mean()*100)}
            name=test+' versus '+corpus;report['comparisons'][name]=row
            np.savez_compressed(args.output/(name.replace(' ','_')+'.npz'),reference_smiles=np.array(smiles),max_tanimoto=maximum,exact=exact,firstblock=exact2d)
            print(name,row,flush=True)
    write(args.output/'complete.json',report)


if __name__=='__main__':main()
