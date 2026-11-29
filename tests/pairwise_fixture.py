"""Synthetic manuscript artifacts, including duplicate 2D identities and >64 negatives."""

from pathlib import Path
import json
import numpy as np


def make_artifacts(root):
    rng = np.random.default_rng(2026)

    def save(p, **d):
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **d)

    def dataset(n, start):
        counts = rng.integers(65, 85, n)
        off = np.r_[0, np.cumsum(counts)]
        x = rng.normal(size=(off[-1], 19)).astype("float32")
        y = np.zeros(off[-1], int)
        y[off[:-1]] = 1
        x[:, 0] += y * 0.5
        refs = np.array([f"k{i}" for i in range(n)])
        keys = np.full(off[-1], "other", dtype="U20")
        keys[off[:-1]] = refs
        keys[off[:-1] + 1] = refs
        return dict(
            X=x,
            labels_canonical=y,
            offsets=off,
            original_query_ids=np.arange(start, start + n),
            feature_names=np.array(
                ["s_flare", "s_jestr", "s_iceberg"] + [f"f{i}" for i in range(16)]
            ),
            candidate_keys=keys,
            reference_keys=refs,
            candidate_smiles=np.array([f"s{i}" for i in range(off[-1])]),
            reference_smiles=np.array([f"s{i}" for i in off[:-1]]),
        )

    val = dataset(30, 10)
    test = dataset(9, 100)
    fit = np.r_[np.arange(20, 27), np.arange(20)]
    select = np.arange(27, 30)
    base = root / "features"
    updated = root / "massspecgym"
    inputs = root / "selection/inputs"
    for setting, algo in [
        ("formula", "lambdamart"),
        ("mass", "mlp"),
        ("decoy", "yetirank"),
    ]:
        save(
            updated / setting / algo / "seed_42/split.npz",
            fit_query_ids=val["original_query_ids"][fit],
            selection_query_ids=val["original_query_ids"][select],
        )
        for split, d in [("val", val), ("test", test)]:
            save(
                updated / "inputs" / f"{setting}_{split}.npz",
                offsets=d["offsets"],
                query_ids=d["original_query_ids"],
                feature_names=d["feature_names"],
                iceberg=rng.normal(size=len(d["X"])).astype("float32"),
            )
            if setting == "formula":
                p = base / "massspecgym/formula" / f"{split}.npz"
            elif setting == "mass":
                p = (
                    root
                    / "features/massspecgym/mass"
                    / split
                    / "features.npz"
                )
            else:
                p = base / "massspecgym/decoy" / split / "features.npz"
            save(p, **d)
    for setting in ["decoy", "sv_pubchem", "sv_decoy"]:
        p = inputs / setting
        save(
            p / "queries.npz",
            training_indices=fit,
            evaluation_indices=select,
            offsets=val["offsets"],
            original_query_ids=val["original_query_ids"],
        )
        np.save(p / "X.npy", val["X"][:, :18] if setting.startswith("sv") else val["X"])
        np.save(p / "labels_canonical.npy", val["labels_canonical"])
    for pool in ["pubchem", "decoy"]:
        for split, d in [("val", val), ("test", test)]:
            p = base / "spectraverse" / pool / split
            p.mkdir(parents=True, exist_ok=True)
            names = list(d["feature_names"][:18])
            (p / "manifest.json").write_text(
                json.dumps(
                    dict(
                        features=names,
                        queries=len(d["original_query_ids"]),
                        shards=[dict(file="shard.npz")],
                    )
                )
            )
            save(
                p / "structures.npz",
                keys_2d=d["candidate_keys"],
                smiles=d["candidate_smiles"],
            )
            save(
                p / "shard.npz",
                X=d["X"][:, :18],
                feature_names=names,
                offsets=d["offsets"],
                original_query_ids=d["original_query_ids"],
                candidate_structure_ids=np.arange(len(d["X"])),
                reference_structure_ids=d["offsets"][:-1],
            )
