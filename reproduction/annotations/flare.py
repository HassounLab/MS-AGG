"""Prepare query pools and run the retained official FLARE inference workflow."""

import argparse
import csv
from functools import partial
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import numpy as np
from msagg.features.spectra import read_mgf
from msagg.data import sha256


def precursor_formula(neutral, adduct):
    charged = neutral.endswith("+")
    composition = neutral[:-1] if charged else neutral
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", composition)
    if "".join(e + n for e, n in parts) != composition or len(
        {e for e, n in parts}
    ) != len(parts):
        raise ValueError("Invalid formula")
    counts = {e: int(n or 1) for e, n in parts}
    if charged:
        if adduct != "[M+H]+":
            raise ValueError("Unsupported charged formula/adduct combination")
    else:
        added = {"[M+H]+": "H", "[M+Na]+": "Na"}[adduct]
        counts[added] = counts.get(added, 0) + 1
    order = [e for e in ("C", "H") if e in counts] + sorted(
        e for e in counts if e not in ("C", "H")
    )
    return "".join(e + (str(counts[e]) if counts[e] != 1 else "") for e in order)


def prepare(mgf, fold, candidates, formulas, work):
    pools = [json.loads(s) for s in candidates.read_text().splitlines() if s.strip()]
    mapping = {str(r["query_id"]): r for r in pools}
    if len(mapping) != len(pools):
        raise ValueError("Duplicate query ID")
    predicted = None
    if formulas:
        with formulas.open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        predicted = {r["identifier"]: r["formula"] for r in rows}
        if len(predicted) != len(rows):
            raise ValueError("Duplicate formula ID")
    work.mkdir(parents=True, exist_ok=False)
    fields = [
        "identifier",
        "smiles",
        "mzs",
        "intensities",
        "precursor_mz",
        "formula",
        "precursor_formula",
        "adduct",
        "fold",
    ]
    seen = set()
    with (
        (work / "test.mgf").open("w") as spectra,
        (work / "labels.tsv").open("w") as labels,
        (work / "flare_test.tsv").open("w") as data,
    ):
        label_writer = csv.DictWriter(
            labels,
            fieldnames=["spec", "formula", "ionization", "smiles"],
            delimiter="\t",
        )
        writer = csv.DictWriter(data, fieldnames=fields, delimiter="\t")
        label_writer.writeheader()
        writer.writeheader()
        for s in read_mgf(mgf, fold):
            ident = s["query_id"]
            if ident not in mapping:
                continue
            if ident in seen:
                raise ValueError("Duplicate spectrum ID")
            seen.add(ident)
            formula = predicted[ident] if predicted is not None else s["formula"]
            if not formula or not s["adduct"]:
                raise ValueError(f"Formula/adduct required: {ident}")
            spectra.write(
                f"BEGIN IONS\nID={ident}\nPEPMASS={s['precursor_mz']:.6f}\nFORMULA={formula}\nIONIZATION={s['adduct']}\n"
            )
            spectra.writelines(
                f"{mz:.6f} {inten:.6f}\n" for mz, inten in zip(s["mz"], s["intensity"])
            )
            spectra.write("END IONS\n")
            label_writer.writerow(
                dict(spec=ident, formula=formula, ionization=s["adduct"], smiles="")
            )
            # Identifier keys preserve distinct pools for spectra of one molecule.
            writer.writerow(
                dict(
                    identifier=ident,
                    smiles=ident,
                    mzs=",".join(f"{v:.6f}" for v in s["mz"]),
                    intensities=",".join(f"{v:.6f}" for v in s["intensity"]),
                    precursor_mz=f"{s['precursor_mz']:.6f}",
                    formula=formula,
                    precursor_formula=precursor_formula(formula, s["adduct"])
                    if predicted is not None
                    else s["precursor_formula"] or formula,
                    adduct=s["adduct"],
                    fold="test",
                )
            )
    if seen != set(mapping):
        raise ValueError("Candidate queries missing from MGF")
    (work / "candidates.json").write_text(
        json.dumps({k: v["canons"] for k, v in mapping.items()})
    )
    return pools


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--mist-source", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="For Spectraverse, use the FLARE checkpoint with the highest validation Hit@1.")
    p.add_argument("--params", type=Path, required=True)
    p.add_argument("--mgf", type=Path, required=True)
    p.add_argument("--fold", choices=["val", "test"])
    p.add_argument(
        "--setting",
        choices=["mass", "formula", "decoy", "sv_pubchem", "sv_decoy"],
        required=True,
    )
    p.add_argument("--formulas", type=Path)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--accelerator", choices=["cpu", "gpu"], default="gpu")
    a = p.parse_args()
    if a.setting == "mass" and a.formulas is None:
        p.error("Mass-based pools require MIST-CF predictions via --formulas")
    if a.output.exists():
        raise FileExistsError(a.output)
    a.work = a.work.resolve()
    pools = prepare(a.mgf, a.fold, a.candidates, a.formulas, a.work)
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        str(a.mist_source.resolve() / "src") + os.pathsep + env.get("PYTHONPATH", "")
    )
    subprocess.run(
        [
            sys.executable,
            str(a.mist_source.resolve() / "src/mist/subformulae/assign_subformulae.py"),
            "--spec-files",
            str(a.work / "test.mgf"),
            "--labels-file",
            str(a.work / "labels.tsv"),
            "--mass-diff-thresh",
            "20",
            "--mass-diff-type",
            "ppm",
            "--inten-thresh",
            "0.001",
            "--max-formulae",
            "50",
            "--num-workers",
            str(a.workers),
            "--feature-id",
            "ID",
            "--output-dir",
            str(a.work / "subformulae"),
        ],
        env=env,
        check=True,
    )
    sys.path[:0] = [str(a.source.resolve() / "_deps"), str(a.source.resolve())]
    import yaml
    import pandas as pd
    import pytorch_lightning as pl
    from massspecgym.models.base import Stage
    from flare.data.data_module import TestDataModule
    from flare.data.datasets import ContrastiveDataset
    from flare.utils.data import (
        get_spec_featurizer,
        get_mol_featurizer,
        get_test_ms_dataset,
    )

    # Upstream imports models through this module first to resolve its cycle.
    from flare.utils.models import get_model  # noqa: F401
    from flare.models.contrastive import FilipContrastive

    params = yaml.safe_load(a.params.read_text())
    directory = a.work / "evaluation"
    directory.mkdir()
    result_path = directory / "result.pkl"
    params.update(
        dataset_pth=str(a.work / "flare_test.tsv"),
        candidates_pth=str(a.work / "candidates.json"),
        subformula_dir_pth=str(a.work / "subformulae"),
        split_pth=None,
        experiment_dir=str(directory),
        df_test_path=str(result_path),
        checkpoint_pth=str(a.checkpoint.resolve()),
        num_workers=a.workers,
        batch_size=a.batch_size,
        devices=[0] if a.accelerator == "gpu" else 1,
        accelerator=a.accelerator,
        debug=False,
    )
    pl.seed_everything(params["seed"])
    dataset = get_test_ms_dataset(
        params["spectra_view"],
        params["molecule_view"],
        get_spec_featurizer(params["spectra_view"], params),
        get_mol_featurizer(params["molecule_view"], params),
        params,
    )
    collate = partial(
        ContrastiveDataset.collate_fn,
        spec_enc=params["spec_enc"],
        spectra_view=params["spectra_view"],
        stage=Stage.TEST,
    )
    data = TestDataModule(
        dataset=dataset,
        collate_fn=collate,
        split_pth=None,
        batch_size=a.batch_size,
        num_workers=a.workers,
    )
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    model = FilipContrastive.load_from_checkpoint(
        str(a.checkpoint),
        map_location="cpu",
        log_only_loss_at_stages=[],
        df_test_path=str(result_path),
    )
    model.df_test_path = str(result_path)
    model.external_test = False
    data.prepare_data()
    data.setup(stage="test")
    pl.Trainer(
        accelerator=a.accelerator,
        devices=params["devices"],
        default_root_dir=str(directory),
        logger=False,
        enable_checkpointing=False,
    ).test(model, datamodule=data)
    frame = pd.read_pickle(result_path)
    by_id = {
        str(row.identifier): dict(zip(row.candidates, row.scores))
        for row in frame.itertuples()
    }
    missing = {}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as out:
        for row in pools:
            mapping = by_id.get(str(row["query_id"]), {})
            values = np.asarray(
                [mapping.get(s, np.nan) for s in row["canons"]], dtype=float
            )
            bad = ~np.isfinite(values)
            missing[str(row["query_id"])] = int(bad.sum())
            values[bad] = float(values[~bad].min()) - 1 if (~bad).any() else 0.0
            out.write(
                json.dumps(
                    dict(
                        query_id=row["query_id"],
                        canons=row["canons"],
                        scores=values.tolist(),
                    ),
                    allow_nan=False,
                )
                + "\n"
            )
    a.output.with_suffix(".manifest.json").write_text(
        json.dumps(
            dict(
                checkpoint_sha256=sha256(a.checkpoint),
                params_sha256=sha256(a.params),
                mgf_sha256=sha256(a.mgf),
                candidate_sha256=sha256(a.candidates),
                formula_sha256=sha256(a.formulas) if a.formulas else None,
                missing_candidate_counts=missing,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
