"""Encode MGF spectra and predict the four fingerprints used by MS-AGG."""

import argparse
import csv
import itertools
import json
from pathlib import Path
import numpy as np
import torch
from msagg.data import sha256
from .spectra import read_mgf, prepare_peaks, metadata_vector
from .dreams_encoder import load_encoder
from .fingerprint_models import (
    MultiFPMapperR3,
    MultiFPMapperAvalon,
    MultiFPMapperDiverse,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mgf", type=Path, required=True)
    p.add_argument("--fold", choices=["train", "val", "test"])
    p.add_argument(
        "--setting",
        choices=["mass", "formula", "decoy", "sv_pubchem", "sv_decoy"],
        required=True,
    )
    p.add_argument(
        "--formulas",
        type=Path,
        help="TSV with identifier and formula columns; required for mass",
    )
    p.add_argument("--dreams-checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.setting == "mass" and a.formulas is None:
        p.error("Mass pools require MIST-CF predictions via --formulas")
    if a.batch_size < 1 or (a.limit is not None and a.limit < 1):
        p.error("Batch size and limit must be positive")
    predicted = None
    if a.formulas is not None:
        with a.formulas.open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        predicted = {row["identifier"]: row["formula"] for row in rows}
        if len(predicted) != len(rows):
            raise ValueError("Duplicate formula identifiers")
    a.output.mkdir(parents=True, exist_ok=False)
    sv = a.setting.startswith("sv_")
    benchmark = "spectraverse" if sv else "massspecgym"
    names = [f"{benchmark}/{name}.pt" for name in ("morgan", "avalon", "multitask")]
    models = [MultiFPMapperR3(), MultiFPMapperAvalon(), MultiFPMapperDiverse(n_tasks=7)]
    hashes = {}
    for model, name in zip(models, names):
        path = a.checkpoint_root / name
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.to(a.device).eval()
        hashes[name] = sha256(path)
    encoder = load_encoder(a.dreams_checkpoint).to(a.device).eval()
    records = read_mgf(a.mgf, a.fold)
    if a.limit is not None:
        records = itertools.islice(records, a.limit)
    seen, shards = set(), []
    with torch.inference_mode():
        while True:
            batch = list(itertools.islice(records, a.batch_size))
            if not batch:
                break
            identifiers = [s["query_id"] for s in batch]
            if seen.intersection(identifiers) or len(set(identifiers)) != len(
                identifiers
            ):
                raise ValueError("Duplicate spectrum identifiers")
            seen.update(identifiers)
            prepared = [prepare_peaks(s) for s in batch]
            peaks = torch.from_numpy(np.stack([v[0] for v in prepared])).to(a.device)
            mask = torch.from_numpy(np.stack([v[1] for v in prepared])).to(a.device)
            formulas = [
                predicted[s["query_id"]] if predicted is not None else s["formula"]
                for s in batch
            ]
            if any(not formula for formula in formulas):
                raise ValueError(
                    "A supplied or predicted formula is required for each query"
                )
            meta = torch.from_numpy(
                np.stack(
                    [
                        metadata_vector(s, v[1], benchmark, formula)
                        for s, v, formula in zip(batch, prepared, formulas)
                    ]
                )
            ).to(a.device)
            tokens = encoder(peaks, charge=None)
            pooled = (tokens * mask.unsqueeze(-1)).sum(1) / mask.sum(1).clamp(
                min=1e-9
            ).unsqueeze(-1)
            embeddings = pooled.float().cpu().numpy()
            embeddings /= np.linalg.norm(embeddings, axis=-1, keepdims=True) + 1e-8
            # The retained mapper inputs were stored as float16 DreaMS tokens.
            mapper_tokens = tokens.half().float()
            r3, r2, _, _ = models[0](mapper_tokens, mask, meta)
            av = models[1](mapper_tokens, mask, meta)[0]
            ap = models[2](mapper_tokens, mask, meta)[4]
            filename = f"queries-{len(shards):05d}.npz"
            np.savez_compressed(
                a.output / filename,
                query_ids=np.asarray(identifiers),
                embeddings=embeddings,
                **{
                    name: torch.sigmoid(value).cpu().numpy()
                    for name, value in [("r3", r3), ("r2", r2), ("av", av), ("ap", ap)]
                },
            )
            shards.append(
                dict(
                    file=filename,
                    queries=len(batch),
                    sha256=sha256(a.output / filename),
                )
            )
    if not seen:
        raise ValueError("No spectra matched the requested fold")
    manifest = dict(
        setting=a.setting,
        fold=a.fold,
        queries=len(seen),
        shards=shards,
        mgf_sha256=sha256(a.mgf),
        dreams_sha256=sha256(a.dreams_checkpoint),
        checkpoints=hashes,
        formula_source="MIST-CF prediction table"
        if a.setting == "mass"
        else "supplied formula table"
        if predicted is not None
        else "MGF formula",
        formula_sha256=sha256(a.formulas) if a.formulas else None,
    )
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
