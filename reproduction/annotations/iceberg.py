"""Run official ICEBERG retrieval with observed energies or a fixed 30 eV fallback."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from msagg.features.spectra import read_mgf
from msagg.data import sha256

FIELDS = [
    "dataset",
    "spec",
    "smiles",
    "inchikey",
    "ionization",
    "instrument",
    "precursor",
    "formula",
    "collision_energies",
]


def write_tsv(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--gen-checkpoint", type=Path, required=True)
    p.add_argument("--inten-checkpoint", type=Path, required=True)
    p.add_argument("--mgf", type=Path, required=True)
    p.add_argument("--fold", choices=["val", "test"])
    p.add_argument(
        "--energies",
        type=Path,
        required=True,
        help="TSV: identifier, collision_energies (JSON list of observed eV; [] for missing)",
    )
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.source = a.source.resolve()
    a.work = a.work.resolve()
    sys.path.insert(0, str(a.source / "src"))
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    import ms_pred.common as common
    from ms_pred.retrieval import retrieval_benchmark as official

    def rejection(smi):
        mol = Chem.MolFromSmiles(smi)
        return (
            mol is None
            or any(x.GetSymbol() not in common.VALID_ELEMENTS for x in mol.GetAtoms())
            or "." in Chem.MolToSmiles(mol)
        )

    pools = [
        json.loads(line)
        for line in a.candidates.read_text().splitlines()
        if line.strip()
    ]
    by_id = {str(row["query_id"]): row for row in pools}
    if len(by_id) != len(pools):
        raise ValueError("Duplicate candidate query ID")
    with a.energies.open() as stream:
        energy_rows = list(csv.DictReader(stream, delimiter="\t"))
    energy = {
        row["identifier"]: json.loads(row["collision_energies"]) for row in energy_rows
    }
    if len(energy) != len(energy_rows):
        raise ValueError("Duplicate energy query ID")
    a.work.mkdir(parents=True, exist_ok=False)
    data = a.work / "dataset"
    data.mkdir()
    spectra = common.HDF5Dataset(data / "spec_files.hdf5", mode="w")
    query_rows = []
    candidate_rows = []
    used = {}
    seen = set()
    try:
        for s in read_mgf(a.mgf, a.fold):
            ident = s["query_id"]
            if ident not in by_id:
                continue
            if ident in seen:
                raise ValueError("Duplicate spectrum ID")
            seen.add(ident)
            if not s["adduct"]:
                raise ValueError(f"Missing adduct: {ident}")
            observed = energy[ident]
            if not isinstance(observed, list):
                raise ValueError("Energy values must be JSON lists")
            values = [float(v) for v in observed] if observed else [30.0]
            if not np.isfinite(values).all() or min(values) < 0:
                raise ValueError("Invalid observed eV")
            used[ident] = dict(
                values=values, source="observed" if observed else "default_30_eV"
            )
            # Experimental preprocessing uses --use-all: no query structure or
            # formula is supplied, and neither is needed for the observed peaks.
            row = dict(
                dataset="msg_msagg",
                spec=ident,
                smiles="",
                inchikey="",
                ionization=s["adduct"],
                instrument=s["instrument"] or "Orbitrap",
                precursor=s["precursor_mz"],
                formula="",
                collision_energies=repr([str(v) for v in values]),
            )
            query_rows.append(row)
            for smi in sorted(set(by_id[ident]["canons"])):
                if rejection(smi):
                    continue
                candidate_rows.append(
                    dict(
                        row,
                        smiles=smi,
                        inchikey=common.inchikey_from_smiles(smi),
                        formula=rdMolDescriptors.CalcMolFormula(
                            Chem.MolFromSmiles(smi)
                        ),
                    )
                )
            text = "\n".join(
                [
                    f"#compound {ident}",
                    f"#parentmass {s['precursor_mz']}",
                    f"#ionization {s['adduct']}",
                    f"#instrumentation {row['instrument']}",
                    "",
                    ">collision nan eV",
                    *[f"{mz} {inten}" for mz, inten in zip(s["mz"], s["intensity"])],
                ]
            )
            spectra.write_str(ident + ".ms", text)
    finally:
        spectra.close()
    if seen != set(by_id):
        raise ValueError("Candidate queries missing from MGF")
    write_tsv(data / "labels.tsv", query_rows)
    write_tsv(a.work / "candidates.tsv", candidate_rows)

    def run(command, name):
        with (a.work / name).open("w") as log:
            subprocess.run(
                [str(v) for v in command],
                cwd=a.source,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                env=dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1"),
            )

    prediction = a.work / "predictions"
    run(
        [
            sys.executable,
            a.source / "src/ms_pred/iceberg/predict_smis.py",
            "--dataset-labels",
            a.work / "candidates.tsv",
            "--gen-checkpoint",
            a.gen_checkpoint.resolve(),
            "--inten-checkpoint",
            a.inten_checkpoint.resolve(),
            "--save-dir",
            prediction,
            "--batch-size",
            "32",
            "--num-cpu-workers",
            a.workers,
            "--num-gpu-workers",
            "1",
            "--sparse-out",
            "--sparse-k",
            "100",
            "--max-nodes",
            "100",
            "--num-bins",
            "150000",
            "--upper-limit",
            "1500",
            "--binned-out",
            "--adduct-shift",
            "--strict-sanitize",
            "--gpu",
        ],
        "predict.log",
    )
    run(
        [
            sys.executable,
            a.source / "data_scripts/forms/01_assign_subformulae.py",
            "--data-dir",
            data,
            "--labels-file",
            data / "labels.tsv",
            "--use-all",
            "--output-dir-name",
            "no_subform.hdf5",
            "--collision-source",
            "labels",
            "--num-workers",
            a.workers,
        ],
        "preprocess.log",
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(a.output.suffix + ".partial")
    rejected = {}
    with tmp.open("x") as out:
        for row in pools:
            ident = str(row["query_id"])
            entries = official._read_pred_spec_name(
                "pred_" + ident, str(prediction / "preds.hdf5"), 150000, 1500
            )
            if not entries:
                raise ValueError(f"No predictions: {ident}")
            predicted, keys, _ = zip(*entries)
            ce = [common.get_collision_energy(str(v)) for v in used[ident]["values"]]
            observed = official.process_spec_file(
                ident,
                {ident: ce},
                data / "subformulae/no_subform.hdf5",
                150000,
                1500,
                True,
                "msg",
            )
            if not observed or not all(
                v is not None and np.asarray(v).size for v in observed.values()
            ):
                raise ValueError(f"Empty processed spectrum: {ident}")
            distances = official.dist_bin(
                list(predicted), observed, func="entropy", sqrt_inten=True
            )
            if not np.isfinite(distances).all():
                raise ValueError("Nonfinite ICEBERG distance")
            expanded = official.expand_scores_to_full_candidates(
                keys, distances, [common.inchikey_from_smiles(s) for s in row["canons"]]
            )
            bad = np.flatnonzero(~np.isfinite(expanded))
            if any(not rejection(row["canons"][i]) for i in bad):
                raise ValueError(f"Unexpected missing prediction: {ident}")
            expanded[bad] = 1.0
            rejected[ident] = bad.tolist()
            out.write(
                json.dumps(
                    dict(
                        query_id=ident,
                        canons=row["canons"],
                        scores=(-expanded).tolist(),
                    ),
                    allow_nan=False,
                )
                + "\n"
            )
    tmp.replace(a.output)
    a.output.with_suffix(".manifest.json").write_text(
        json.dumps(
            dict(
                gen_checkpoint_sha256=sha256(a.gen_checkpoint),
                inten_checkpoint_sha256=sha256(a.inten_checkpoint),
                energy_table_sha256=sha256(a.energies),
                mgf_sha256=sha256(a.mgf),
                candidate_sha256=sha256(a.candidates),
                energies=used,
                rejected_candidate_indices=rejected,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
