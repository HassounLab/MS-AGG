#!/usr/bin/env python3
"""Verify the five frozen settings and inventory portable release artifacts."""

import argparse
import json
from pathlib import Path
import numpy as np
from reproduction.common import digest, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    root = args.root
    report = {"script_sha256": digest(__file__), "datasets": {}, "files": {}}

    def check(path, expected):
        actual = digest(path)
        if actual != expected:
            raise ValueError(f"Checksum mismatch: {path}")
        report["files"][str(path.relative_to(root))] = {
            "sha256": actual,
            "bytes": path.stat().st_size,
        }

    def monolithic(path):
        with np.load(path, allow_pickle=False) as z:
            offsets = z["offsets"]
            n = len(offsets) - 1
            assert offsets[0] == 0 and np.all(np.diff(offsets) > 0)
            assert len(set(z["query_ids"])) == n
            x = z["X"]
            assert x.shape == (offsets[-1], len(z["feature_names"]))
            assert np.isfinite(x).all()
            assert len(z["labels_canonical"]) == offsets[-1]
            assert np.all(np.add.reduceat(z["labels_canonical"], offsets[:-1]) > 0)
            references, candidates = z["reference_keys"], z["candidate_keys"]
            for i, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
                assert references[i] in candidates[a:b]
            sizes = np.diff(offsets)
            return set(references), {
                "queries": n,
                "candidate_rows": int(offsets[-1]),
                "feature_count": x.shape[1],
                "dtype": str(x.dtype),
                "all_features_finite": True,
                "median_pool": float(np.median(sizes)),
                "mean_pool": float(sizes.mean()),
                "maximum_pool": int(sizes.max()),
            }

    for setting in ["formula", "mass", "decoy"]:
        base = (
            root / "formula"
            if setting == "formula"
            else root / "msgym_features" / setting
        )
        keys = {}
        for split in ["val", "test"]:
            if setting == "formula":
                manifest = json.loads((base / "input_manifest.json").read_text())
                path = base / f"{split}.npz"
                expected = manifest["datasets"][split]["sha256"]
            else:
                manifest = json.loads((base / split / "manifest.json").read_text())
                path = base / split / "features.npz"
                expected = manifest["features_sha256"]
            check(path, expected)
            keys[split], info = monolithic(path)
            report["datasets"][f"MassSpecGym/{setting}/{split}"] = info
            print(setting, split, info, flush=True)
        assert not keys["val"] & keys["test"]
    for setting in ["pubchem", "decoy"]:
        keys = {}
        for split in ["val", "test"]:
            base = root / "spectraverse_features" / setting / split
            m = json.loads((base / "manifest.json").read_text())
            check(base / "structures.npz", m["structures_sha256"])
            check(base / "query_references.npz", m["query_references_sha256"])
            with np.load(base / "query_references.npz", allow_pickle=False) as z:
                keys[split] = set(z["reference_keys"])
            queries = rows = 0
            for shard in m["shards"]:
                check(base / shard["file"], shard["sha256"])
                # The export records row-level chemistry checks; verify the
                # portable matrix and grouping independently, one shard at a time.
                with np.load(base / shard["file"], allow_pickle=False) as z:
                    x, offsets = z["X"], z["offsets"]
                    assert x.shape == (shard["rows"], len(m["features"]))
                    assert np.isfinite(x).all()
                    assert offsets[0] == 0 and offsets[-1] == len(x)
                    assert np.all(np.diff(offsets) > 0)
                    assert np.all(
                        np.add.reduceat(z["labels_canonical"], offsets[:-1]) > 0
                    )
                    queries += len(offsets) - 1
                    rows += len(x)
            assert queries == m["queries"] and rows == m["candidate_rows"]
            assert m["queries_without_2d_reference"] == 0
            info = {
                "queries": queries,
                "candidate_rows": rows,
                "feature_count": len(m["features"]),
                "all_features_finite": True,
                "pool_sizes": m["pool_sizes"],
            }
            report["datasets"][f"Spectraverse/{setting}/{split}"] = info
            print(setting, split, info, flush=True)
        assert not keys["val"] & keys["test"]
    report["validation_test_reference_overlap_2d"] = 0
    included = [
        "formula",
        "formula_runs",
        "formula_analysis",
        "formula_mces",
        "msgym_features",
        "spectraverse_features",
        "spectraverse_predictions",
        "reference_overlap",
        "sources",
    ]
    for folder in included:
        for path in sorted((root / folder).rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Unexpected symlink: {path}")
            if path.is_file() and str(path.relative_to(root)) not in report["files"]:
                report["files"][str(path.relative_to(root))] = {
                    "sha256": digest(path),
                    "bytes": path.stat().st_size,
                }
    for path in sorted(root.glob("spectraverse_*.json")):
        report["files"][path.name] = {
            "sha256": digest(path),
            "bytes": path.stat().st_size,
        }
    report["total_bytes"] = sum(v["bytes"] for v in report["files"].values())
    write(args.output, report)
    print(
        "Verified",
        len(report["files"]),
        "files;",
        report["total_bytes"],
        "bytes",
        flush=True,
    )


if __name__ == "__main__":
    main()
