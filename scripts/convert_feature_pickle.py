#!/usr/bin/env python3
"""Convert a trusted query-dictionary pickle to the release's portable NPZ schema.

Input records must contain canons, gt_canon, and one array per requested feature.
This does not join independently generated score files or infer candidate alignment.
"""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
from rdkit import Chem
from msagg.data import Candidates, sha256
from msagg.models import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True, help="JSON list of feature names in model order")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trusted-pickle", action="store_true", required=True,
                   help="Acknowledge that this local pickle is trusted; pickle can execute code")
    args = p.parse_args()
    sidecar = args.output.with_suffix(".provenance.json")
    if args.output.exists() or sidecar.exists(): raise FileExistsError("Export output already exists")
    names = json.loads(args.features.read_text())
    with args.input.open("rb") as f: records = pickle.load(f)
    cache = {}
    def key(smiles):
        if smiles not in cache:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None: raise ValueError(f"Invalid structure: {smiles}")
            value = Chem.MolToInchiKey(mol)
            if not value: raise ValueError("InChIKey conversion failed")
            cache[smiles] = value.split("-")[0]
        return cache[smiles]
    matrices, sizes, keys, references, queries = [], [], [], [], []
    for query, record in sorted(records.items(), key=lambda pair: str(pair[0])):
        canons = record["canons"]
        matrix = np.stack([np.asarray(record[f], dtype=np.float32) for f in names], axis=1)
        if matrix.shape != (len(canons), len(names)): raise ValueError(f"Feature alignment failed for {query}")
        matrices.append(matrix)
        sizes.append(len(canons))
        keys.extend(key(s) for s in canons)
        references.append(key(record["gt_canon"]))
        queries.append(str(query))
    data = Candidates(np.vstack(matrices), np.r_[0, np.cumsum(sizes)], np.asarray(queries),
                      np.asarray(keys), np.asarray(references), np.asarray(names))
    data.save(args.output)
    write_json(sidecar, {"input_sha256": sha256(args.input), "feature_order": names,
                        "output_sha256": sha256(args.output), "identity": "first InChIKey block",
                        "deduplication": "none; candidate multiplicity preserved",
                        "query_order": "lexicographic string query ID", "queries": len(queries)})


if __name__ == "__main__": main()
