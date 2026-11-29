"""Export manuscript candidate identities and frozen annotation scores for raw-spectrum replay."""

import argparse
import json
from pathlib import Path
import numpy as np
from msagg.features.spectra import read_mgf
from msagg.data import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--mgf", type=Path, required=True)
    p.add_argument(
        "--setting",
        choices=["mass", "formula", "decoy", "sv_pubchem", "sv_decoy"],
        required=True,
    )
    p.add_argument("--fold", choices=["val", "test"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--pools-only",
        action="store_true",
        help="Omit frozen annotation scores for fresh upstream inference",
    )
    a = p.parse_args()
    if a.limit is not None and a.limit < 1:
        p.error("limit must be positive")
    identifiers = [s["query_id"] for s in read_mgf(a.mgf, a.fold)]
    root = a.root
    release = root / "features"
    sv = a.setting.startswith("sv_")
    sources = []

    def chunks():
        if sv:
            folder = release / "spectraverse" / a.setting[3:] / a.fold
            manifest = json.loads((folder / "manifest.json").read_text())
            with np.load(folder / "structures.npz", allow_pickle=False) as z:
                smiles = z["smiles"]
            names = manifest["features"]
            for shard in manifest["shards"]:
                path = folder / shard["file"]
                sources.append(str(path.relative_to(root)))
                with np.load(path, allow_pickle=False) as z:
                    yield (
                        z["X"],
                        z["offsets"],
                        z["original_query_ids"],
                        smiles[z["candidate_structure_ids"]],
                        smiles[z["reference_structure_ids"]],
                        names,
                    )
        else:
            path = (
                release / "massspecgym/formula" / f"{a.fold}.npz"
                if a.setting == "formula"
                else root
                / "features/massspecgym/mass"
                / a.fold
                / "features.npz"
                if a.setting == "mass"
                else release / "massspecgym/decoy" / a.fold / "features.npz"
            )
            sources.append(str(path.relative_to(root)))
            overlay = (
                root / "massspecgym/inputs" / f"{a.setting}_{a.fold}.npz"
            )
            with (
                np.load(path, allow_pickle=False) as z,
                np.load(overlay, allow_pickle=False) as u,
            ):
                np.testing.assert_array_equal(z["original_query_ids"], u["query_ids"])
                np.testing.assert_array_equal(z["offsets"], u["offsets"])
                names = z["feature_names"].tolist()
                x = z["X"]
                x[:, names.index("s_iceberg")] = u["iceberg"]
                sources.append(str(overlay.relative_to(root)))
                yield (
                    x,
                    z["offsets"],
                    z["original_query_ids"],
                    z["candidate_smiles"],
                    z["reference_smiles"],
                    names,
                )

    a.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    last = -1
    with a.output.open("x") as out:
        for x, offsets, ids, smiles, refs, names in chunks():
            for i, qi in enumerate(ids):
                qi = int(qi)
                if qi <= last or qi >= len(identifiers):
                    raise ValueError(
                        "Candidate query order does not match benchmark MGF"
                    )
                last = qi
                start, stop = offsets[i : i + 2]
                scores = {
                    name: x[start:stop, names.index(name)].tolist()
                    for name in ["s_flare", "s_jestr"] + ([] if sv else ["s_iceberg"])
                }
                row = dict(
                    query_id=identifiers[qi],
                    canons=smiles[start:stop].tolist(),
                    reference_smiles=str(refs[i]),
                    annotation_scores=scores,
                )
                if a.pools_only:
                    row.pop("annotation_scores")
                out.write(json.dumps(row, allow_nan=False) + "\n")
                count += 1
                if a.limit is not None and count >= a.limit:
                    break
            if a.limit is not None and count >= a.limit:
                break
    a.output.with_suffix(".manifest.json").write_text(
        json.dumps(
            dict(
                setting=a.setting,
                fold=a.fold,
                queries=count,
                source_files=sources,
                mgf_sha256=sha256(a.mgf),
                sha256=sha256(a.output),
                scores="omitted"
                if a.pools_only
                else "frozen manuscript annotation scores",
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
