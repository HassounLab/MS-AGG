#!/usr/bin/env python3
"""Freeze validation-only arrays and declared inner partitions for new selection runs."""
import argparse
import json
from pathlib import Path
import numpy as np
from reproduction.common import digest, write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(); protocol=json.loads(args.protocol.read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    for setting, conf in protocol['settings'].items():
        dest=args.output/setting;dest.mkdir()
        src=args.inputs/conf['validation_source']
        if setting.startswith('sv_'):
            m=json.loads((src/'manifest.json').read_text())
            assert digest(src/'structures.npz')==m['structures_sha256']
            with np.load(src/'structures.npz',allow_pickle=False) as z:keys=z['keys_2d']
            n=sum(s['rows'] for s in m['shards']);names=m['features']
            X=np.lib.format.open_memmap(dest/'X.npy',mode='w+',dtype=np.float32,shape=(n,len(names)))
            yc=np.lib.format.open_memmap(dest/'labels_canonical.npy',mode='w+',dtype=np.uint8,shape=(n,))
            yk=np.lib.format.open_memmap(dest/'labels_2d.npy',mode='w+',dtype=np.uint8,shape=(n,))
            offset=[0];qids=[];refs=[];start=0
            for sh in m['shards']:
                assert digest(src/sh['file'])==sh['sha256']
                with np.load(src/sh['file'],allow_pickle=False) as z:
                    x=z['X'];end=start+len(x);X[start:end]=x;yc[start:end]=z['labels_canonical']
                    assert np.isfinite(x).all()
                    for i,(a,b) in enumerate(zip(z['offsets'][:-1],z['offsets'][1:])):
                        key=keys[z['reference_structure_ids'][i]]
                        yk[start+a:start+b]=(keys[z['candidate_structure_ids'][a:b]]==key)
                        refs.append(key);qids.append(int(z['original_query_ids'][i]));offset.append(start+int(b))
                    start=end
            assert start==n
            for z in [X,yc,yk]:z.flush()
            del X,yc,yk,keys
            offset=np.asarray(offset);qids=np.asarray(qids);refs=np.asarray(refs)
            source_hash=digest(src/'manifest.json')
        else:
            m=json.loads((src.parent/conf['manifest_file']).read_text())
            expected=m['datasets']['val']['sha256'] if setting=='formula' else m['features_sha256']
            assert digest(src)==expected
            with np.load(src,allow_pickle=False) as z:
                np.save(dest/'X.npy',z['X']);np.save(dest/'labels_canonical.npy',z['labels_canonical'].astype(np.uint8))
                offset=z['offsets'];qids=z['original_query_ids'];refs=z['reference_keys'];names=list(z['feature_names'])
                yk=np.empty(len(z['labels_canonical']),dtype=np.uint8);cand=z['candidate_keys']
                for i,(a,b) in enumerate(zip(offset[:-1],offset[1:])):yk[a:b]=(cand[a:b]==refs[i])
                np.save(dest/'labels_2d.npy',yk)
            source_hash=digest(src.parent/conf['manifest_file'])
        assert list(qids)==sorted(qids) and len(set(qids))==len(qids)
        order=np.random.default_rng(conf['split_seed']).permutation(len(qids))
        if conf['split_order']=='historical_decoy':
            cut=int(.9*len(qids));train=order[:cut];evaluation=order[cut:]
        else:
            ne=round(.1*len(qids));train=np.sort(order[ne:]);evaluation=np.sort(order[:ne])
        assert not set(train)&set(evaluation) and len(train)+len(evaluation)==len(qids)
        np.savez_compressed(dest/'queries.npz',offsets=offset,original_query_ids=qids,reference_keys=refs,
                            training_indices=train,evaluation_indices=evaluation,feature_names=np.asarray(names))
        report={'setting':setting,'purpose':'New validation-only selection verification; not a recovered historical selection',
                'protocol_sha256':digest(args.protocol),'script_sha256':digest(__file__),
                'source_manifest_sha256':source_hash,'queries':len(qids),'rows':int(offset[-1]),
                'training_queries':len(train),'evaluation_queries':len(evaluation),
                'inner_shared_reference_molecules':len(set(refs[train])&set(refs[evaluation])),
                'files':{f.name:digest(f) for f in dest.iterdir()}}
        write(dest/'complete.json',report);print(setting,report['training_queries'],report['evaluation_queries'],flush=True)


if __name__=='__main__':main()
