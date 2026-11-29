"""Export the frozen reference libraries used by the manuscript feature builders."""

import argparse
import json
import pickle
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
from msagg.data import sha256


def canonical(smiles):
    molecule = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(molecule, canonical=True) if molecule is not None else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument(
        "--setting", choices=["massspecgym", "sv_pubchem", "sv_decoy"], required=True
    )
    p.add_argument("--fold", choices=["val", "test"], required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    r = a.source_root / "NearestNeigh/results_mol_nn"
    arrays = {}
    RDLogger.DisableLog("rdApp.*")

    def save(name, value):
        path = a.output / (name + ".npy")
        np.save(path, value, allow_pickle=False)
        arrays[name] = dict(
            file=path.name,
            shape=list(value.shape),
            dtype=str(value.dtype),
            sha256=sha256(path),
        )

    if a.setting == "massspecgym":
        # These are benchmark-specific exclusions fixed before query scoring.

        excluded = set()
        meta = None
        with (a.source_root / "SpecBridge/data/MassSpecGym_canonical.mgf").open() as f:
            for line in f:
                line = line.strip()
                if line == "BEGIN IONS":
                    meta = {}
                elif line == "END IONS":
                    if meta.get("FOLD", "").lower() == a.fold:
                        c = canonical(meta.get("SMILES", ""))
                        if c:
                            excluded.add(c)
                    meta = None
                elif meta is not None and "=" in line:
                    k, v = line.split("=", 1)
                    meta[k] = v
        smiles = (r / "msgym_smiles_train.txt").read_text().splitlines()
        train = np.load(r / "msgym_spec_emb_train.npy", mmap_mode="r")
        train24 = np.load(r / "exp216_msgym_train_morgan_r2_4096.npy", mmap_mode="r")
        save(
            "mol_r3",
            np.load(r / f"corrmsg_mol_lib_{a.fold}.npy", mmap_mode="r").astype(
                np.uint8
            ),
        )
        with (r / "exp170_pool_r3_cache.pkl").open("rb") as f:
            pool = pickle.load(f)
        save("pool_embeddings", pool["stacked_spec_emb"])
        save("pool_molecule_ids", pool["stacked_mol_idx"])
        save("pool_r3", pool["pool_r3_fps"])
        del pool
    else:
        name = (
            ("sv_decoy_sigs_" + a.fold + ".pkl")
            if a.setting == "sv_decoy"
            else ("exp260_sv_" + a.fold + "_sigs.pkl")
        )
        with (r / name).open("rb") as f:
            records = pickle.load(f)
        excluded = {c for row in records.values() if (c := canonical(row["gt_canon"]))}
        del records
        smiles = (r / "sv_train_smiles.txt").read_text().splitlines()
        train = np.load(r / "spec_emb_train.npy", mmap_mode="r")
        train24 = np.load(r / "sv_train_r24.npy", mmap_mode="r")
        train3 = np.load(r / "multifp_r3_train.npz")["morgan_r3"]
    save("train_embeddings", train)
    save("train_r24", train24)
    lookup = {}
    ids = []
    representatives = []
    for i, sm in enumerate(smiles):
        if sm not in lookup:
            lookup[sm] = len(lookup)
            representatives.append(i)
        ids.append(lookup[sm])
    ids = np.asarray(ids, dtype=np.int64)
    representatives = np.asarray(representatives, dtype=np.int64)
    assert len(ids) == len(train) == len(train24)
    save("train_molecule_ids", ids)
    save("train_representatives", representatives)
    if a.setting != "massspecgym":
        save("pool_embeddings", train)
        save("pool_molecule_ids", ids)
        save("pool_r3", train3[representatives].astype(np.uint8))
    cache = {}
    fps = {}
    indices = []
    canons = []
    for i, sm in enumerate((r / "msnlib_spec_smi.txt").read_text().splitlines()):
        if sm not in cache:
            cache[sm] = canonical(sm)
        c = cache[sm]
        if c is None or c in excluded:
            continue
        if c not in fps:
            fps[c] = np.asarray(
                AllChem.GetMorganFingerprintAsBitVect(
                    Chem.MolFromSmiles(c), 3, nBits=8192, useChirality=False
                ),
                dtype=np.uint8,
            )
        indices.append(i)
        canons.append(c)
    save("msn_embeddings", np.load(r / "msnlib_spec_emb.npy", mmap_mode="r")[indices])
    save("msn_r3", np.stack([fps[c] for c in canons]))
    if a.setting != "massspecgym":
        mols = {}
        for i, c in enumerate(smiles):
            if c and c not in excluded and c not in mols:
                mols[c] = train3[i].astype(np.uint8)
        for c in canons:
            if c not in excluded and c not in mols:
                mols[c] = fps[c]
        save("mol_r3", np.stack([mols[c] for c in sorted(mols)]))
    else:
        name = (
            "corrmsg_msnlib_nn.npz" if a.fold == "test" else "corrmsg_msnlib_nn_val.npz"
        )
        with np.load(r / name) as frozen:
            exported = np.load(a.output / "msn_r3.npy", mmap_mode="r")
            assert frozen["spec_morgan"].shape == exported.shape
            # Full equality validates exclusions and reference-row order.
            np.testing.assert_array_equal(frozen["spec_morgan"], exported)
    (a.output / "manifest.json").write_text(
        json.dumps(
            dict(
                schema="msagg-reference-library-v1",
                setting=a.setting,
                fold=a.fold,
                arrays=arrays,
                excluded_molecules=len(excluded),
            ),
            indent=2,
        )
        + "\n"
    )
    print("EXPORTED", a.setting, a.fold, flush=True)


if __name__ == "__main__":
    main()
