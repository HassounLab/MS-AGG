"""Construct candidate matrices from encoded spectra and a frozen reference library."""

import argparse
import json
from pathlib import Path
import numpy as np
from rdkit import Chem
from msagg.data import Candidates, sha256
from .neighborhoods import (
    FEATURES,
    ReferenceLibrary,
    fingerprints,
    query_neighbors,
    score_candidates,
)


def load_library(folder, verify=True):
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["schema"] != "msagg-reference-library-v1":
        raise ValueError("Unknown library schema")
    arrays = {}
    for name, info in manifest["arrays"].items():
        path = folder / info["file"]
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Library path escapes folder")
        if verify and sha256(path) != info["sha256"]:
            raise ValueError(f"Library checksum mismatch: {name}")
        arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(arrays[name].shape) != info["shape"]:
            raise ValueError(f"Library shape mismatch: {name}")
    return arrays, manifest


def structure_key(smiles):
    if not smiles:
        return ""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    key = Chem.MolToInchiKey(molecule)
    if not key:
        raise ValueError(f"No InChIKey: {smiles}")
    return key.split("-")[0]


def records(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoded", type=Path, required=True)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument(
        "--candidates",
        type=Path,
        required=True,
        help="JSONL records in spectrum order with query_id, canons and aligned annotation_scores",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--queries-per-shard", type=int, default=64)
    p.add_argument("--internal-only", action="store_true")
    p.add_argument(
        "--stream-library",
        action="store_true",
        help="Transfer reference tensors for each query instead of caching them on the device",
    )
    a = p.parse_args()
    if a.queries_per_shard < 1:
        p.error("queries-per-shard must be positive")
    encoded = json.loads((a.encoded / "manifest.json").read_text())
    library, metadata = load_library(a.library)
    library = ReferenceLibrary(library, cache=not a.stream_library)
    expected = (
        "massspecgym"
        if not encoded["setting"].startswith("sv_")
        else encoded["setting"]
    )
    if encoded.get("fold") and metadata["fold"] != encoded["fold"]:
        raise ValueError("Reference library and query fold do not match")
    if metadata["setting"] != expected:
        raise ValueError("Reference library and query setting do not match")
    annotations = (
        []
        if a.internal_only
        else ["s_flare", "s_jestr"]
        + ([] if expected.startswith("sv") else ["s_iceberg"])
    )
    names = FEATURES + annotations
    a.output.mkdir(parents=True, exist_ok=False)
    candidates = records(a.candidates)
    pending = next(candidates, None)
    seen = set()
    batch = []
    outputs = []

    def flush():
        if not batch:
            return
        ids = np.asarray([row["id"] for row in batch])
        counts = [len(row["canons"]) for row in batch]
        smiles = np.concatenate([row["canons"] for row in batch])
        refs = np.asarray([row["reference"] for row in batch])
        matrix = np.vstack([row["X"] for row in batch])
        keys = np.asarray([structure_key(s) for s in smiles])
        data = Candidates(
            matrix,
            np.r_[0, np.cumsum(counts)],
            ids,
            keys,
            np.asarray([structure_key(s) for s in refs]),
            np.asarray(names),
        )
        path = a.output / f"features-{len(outputs):05d}.npz"
        data.save(path)
        outputs.append(
            dict(
                file=path.name,
                queries=len(batch),
                candidates=len(matrix),
                sha256=sha256(path),
            )
        )
        batch.clear()

    for shard in encoded["shards"]:
        path = a.encoded / shard["file"]
        if sha256(path) != shard["sha256"]:
            raise ValueError("Encoded query checksum mismatch")
        with np.load(path, allow_pickle=False) as z:
            for i, identifier in enumerate(z["query_ids"]):
                if pending is None:
                    break
                if str(identifier) != str(pending["query_id"]):
                    continue
                if identifier in seen:
                    raise ValueError("Duplicate candidate query ID")
                seen.add(str(identifier))
                smiles = pending["canons"]
                if not smiles:
                    raise ValueError("Empty candidate pool")
                prediction = {key: z[key][i] for key in ["r3", "r2", "av", "ap"]}
                embedding = z["embeddings"][i]
                neighbors = query_neighbors(
                    embedding, prediction["r3"], library, a.device
                )
                values = score_candidates(
                    fingerprints(smiles),
                    prediction,
                    embedding,
                    library,
                    neighbors,
                    a.device,
                )
                for name in annotations:
                    score = np.asarray(
                        pending["annotation_scores"][name], dtype=np.float32
                    )
                    if score.shape != (len(smiles),) or not np.isfinite(score).all():
                        raise ValueError(
                            f"Invalid aligned scores for {identifier}: {name}"
                        )
                    values = np.column_stack([values, score])
                batch.append(
                    dict(
                        id=str(identifier),
                        canons=smiles,
                        reference=pending.get("reference_smiles", ""),
                        X=values,
                    )
                )
                pending = next(candidates, None)
                if len(batch) >= a.queries_per_shard:
                    flush()
    if pending is not None:
        raise ValueError(
            f"Candidate query not found in spectrum order: {pending['query_id']}"
        )
    if not seen:
        raise ValueError("No candidate queries were scored")
    flush()
    manifest = dict(
        schema="msagg-feature-shards-v1",
        features=names,
        queries=len(seen),
        shards=outputs,
        encoded_manifest_sha256=sha256(a.encoded / "manifest.json"),
        library_manifest_sha256=sha256(a.library / "manifest.json"),
        candidate_input_sha256=sha256(a.candidates),
    )
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
