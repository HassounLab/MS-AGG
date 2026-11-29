#!/usr/bin/env python3
"""Package a verified artifact tree, checking each byte stream while archiving."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
from reproduction.common import digest, write


class CheckedReader:
    def __init__(self, stream):
        self.stream = stream
        self.sha = hashlib.sha256()

    def read(self, size=-1):
        data = self.stream.read(size)
        self.sha.update(data)
        return data


def group(name):
    if name.startswith("formula/"):
        return "formula-inputs"
    if name.startswith(("formula_runs/", "formula_analysis/", "formula_mces/")):
        return "formula-models-results"
    if name.startswith("msgym_features/"):
        return "msgym-mass-decoy-inputs"
    if name.startswith("spectraverse_features/pubchem/"):
        return "spectraverse-pubchem-inputs"
    if name.startswith("spectraverse_features/decoy/"):
        return "spectraverse-decoy-inputs"
    return "numerical-evidence"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.root / "artifact_manifest.json"
    manifest = json.loads(source.read_text())
    groups = {}
    for name, info in manifest["files"].items():
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe member path: {name}")
        groups.setdefault(group(name), []).append((name, info))
    report = {"manifest_sha256": digest(source), "archives": {}}
    for key, members in sorted(groups.items()):
        dest = args.output / f"msagg-{key}.tar"
        with tarfile.open(dest, "w") as archive:
            if key == "numerical-evidence":
                archive.add(source, arcname="artifact_manifest.json", recursive=False)
            for name, info in sorted(members):
                path = args.root / name
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"Expected regular file: {path}")
                entry = archive.gettarinfo(str(path), arcname=name)
                assert entry.size == info["bytes"]
                entry.uid = entry.gid = 0
                entry.uname = entry.gname = ""
                entry.mode = 0o644
                with path.open("rb") as stream:
                    reader = CheckedReader(stream)
                    archive.addfile(entry, reader)
                if reader.sha.hexdigest() != info["sha256"]:
                    raise ValueError(f"Content changed since validation: {name}")
        report["archives"][dest.name] = {
            "sha256": digest(dest),
            "bytes": dest.stat().st_size,
            "manifest_files": len(members),
        }
        print(dest.name, report["archives"][dest.name], flush=True)
    write(args.output / "archives.json", report)
    (args.output / "SHA256SUMS").write_text(
        "".join(f"{v['sha256']}  {k}\n" for k, v in report["archives"].items())
    )


if __name__ == "__main__":
    main()
