"""Align external annotation scores to query IDs and candidate SMILES."""

import argparse
import json
from pathlib import Path
import numpy as np
from msagg.data import sha256


def read_scores(path):
    queries = {}
    with Path(path).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            identifier = str(row["query_id"])
            if identifier in queries:
                raise ValueError(f"Duplicate score query: {identifier}")
            smiles, values = row["canons"], np.asarray(row["scores"], dtype=float)
            if values.shape != (len(smiles),) or not np.isfinite(values).all():
                raise ValueError(f"Invalid scores: {identifier}")
            mapping = {}
            for s, value in zip(smiles, values):
                if s in mapping and mapping[s] != value:
                    raise ValueError(
                        f"Conflicting scores for a repeated candidate: {identifier}"
                    )
                mapping[s] = float(value)
            queries[identifier] = mapping
    return queries


def attach(candidates, score_files, output):
    if not score_files or any(
        k not in {"s_flare", "s_jestr", "s_iceberg"} for k in score_files
    ):
        raise ValueError("Use named FLARE, JESTR or ICEBERG score files")
    scores = {name: read_scores(path) for name, path in score_files.items()}
    seen = set()
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".partial")
    with Path(candidates).open() as source, tmp.open("x") as target:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            identifier = str(row["query_id"])
            if identifier in seen or not row["canons"]:
                raise ValueError("Duplicate query or empty candidate pool")
            seen.add(identifier)
            existing = row.setdefault("annotation_scores", {})
            for name, queries in scores.items():
                if name in existing:
                    raise ValueError(
                        f"Refusing to replace existing {name}: {identifier}"
                    )
                if identifier not in queries:
                    raise ValueError(f"Missing {name} query: {identifier}")
                mapping = queries[identifier]
                missing = set(row["canons"]) - set(mapping)
                if missing:
                    raise ValueError(
                        f"Missing {len(missing)} {name} candidates: {identifier}"
                    )
                existing[name] = [mapping[s] for s in row["canons"]]
            target.write(json.dumps(row, allow_nan=False) + "\n")
    if not seen:
        raise ValueError("No candidate queries")
    tmp.replace(output)
    output.with_suffix(".manifest.json").write_text(
        json.dumps(
            {
                "queries": len(seen),
                "candidate_input_sha256": sha256(candidates),
                "score_input_sha256": {k: sha256(v) for k, v in score_files.items()},
                "output_sha256": sha256(output),
            },
            indent=2,
        )
        + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--scores", action="append", required=True, metavar="NAME=PATH")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    files = {}
    for value in a.scores:
        name, path = value.split("=", 1)
        if name in files:
            p.error(f"Duplicate score input: {name}")
        files[name] = Path(path)
    attach(a.candidates, files, a.output)


if __name__ == "__main__":
    main()
