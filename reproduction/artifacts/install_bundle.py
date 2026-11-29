"""Verify and install selected multipart artifact groups from a local directory or HTTPS."""

import argparse
import hashlib
import io
import json
import shutil
import tarfile
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath


def checksum(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            value.update(chunk)
    return value.hexdigest()


def safe_path(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Invalid artifact path: {name}")
    return path


# Older archives use the original experiment directory names.
_ARCHIVE_PATHS = {
    'msagg_release_artifacts/20261008/msgym_features/mass_predicted_formula': 'features/massspecgym/mass',
    'msagg_release_artifacts/20260916/msgym_features': 'features/massspecgym',
    'msagg_release_artifacts/20260916/formula': 'features/massspecgym/formula',
    'msagg_release_artifacts/20260916/spectraverse_features': 'features/spectraverse',
    'msagg_selection_verification_20260918': 'selection',
    'msagg_default30_20261102': 'massspecgym',
    'msagg_mistcf_mass_20261006/mistcf_test.tsv': 'formulas/massspecgym/test.tsv',
    'msagg_mistcf_mass_20261006/mistcf_val.tsv': 'formulas/massspecgym/val.tsv',
    'msagg_sv_budget_sensitivity_20260930/test_mces': 'distances/spectraverse',
    'msagg_pairwise_subsets_20261121': 'checkpoints/pairwise_subsets',
    'msagg_original_tables_20261112': 'checkpoints/pointwise',
    'msagg_sv_four_seeds_20260922': 'checkpoints/spectraverse/pubchem/yetirank/seed_2024',
    'NearestNeigh/results_mol_nn/sv_mces_cache.pkl': 'distances/spectraverse/cache.pkl',
    'NearestNeigh/results_mol_nn/mapper_msgym_msnlib_best.pt': 'checkpoints/fingerprints/massspecgym/morgan.pt',
    'NearestNeigh/results_mol_nn/mapper_sv_msnlib_best.pt': 'checkpoints/fingerprints/spectraverse/morgan.pt',
    'NearestNeigh/results_mol_nn/mapper_msgym_multifp_avalon_best.pt': 'checkpoints/fingerprints/massspecgym/avalon.pt',
    'NearestNeigh/results_mol_nn/mapper_msgym_multifp_diverse_best.pt': 'checkpoints/fingerprints/massspecgym/multitask.pt',
    'NearestNeigh/results_mol_nn/mapper_multifp_avalon_best.pt': 'checkpoints/fingerprints/spectraverse/avalon.pt',
    'NearestNeigh/results_mol_nn/mapper_multifp_diverse_best.pt': 'checkpoints/fingerprints/spectraverse/multitask.pt',
}


def installed_path(name):
    path = safe_path(name)
    for old, new in _ARCHIVE_PATHS.items():
        if path.is_relative_to(old):
            return PurePosixPath(new) / path.relative_to(old)
    return path


class JoinedParts(io.RawIOBase):
    def __init__(self, paths):
        self.paths = iter(paths)
        self.stream = None

    def readable(self):
        return True

    def read(self, size=-1):
        if size < 0:
            raise ValueError("Streaming reader requires a bounded read")
        result = bytearray()
        while len(result) < size:
            if self.stream is None:
                path = next(self.paths, None)
                if path is None:
                    break
                self.stream = path.open("rb")
            chunk = self.stream.read(size - len(result))
            result.extend(chunk)
            if not chunk:
                self.stream.close()
                self.stream = None
        return bytes(result)

    def close(self):
        if self.stream is not None:
            self.stream.close()
        super().close()


def acquire(part, source, cache):
    safe_path(part["file"])
    if "/" in part["file"]:
        raise ValueError("Part names must be basenames")
    path = cache / part["file"]
    if path.exists():
        if path.stat().st_size == part["bytes"] and checksum(path) == part["sha256"]:
            return path
        raise ValueError(f"Cached checksum mismatch: {path}")
    tmp = path.with_suffix(path.suffix + ".partial")
    if source.startswith("https://"):
        origin = urllib.request.urlopen(
            source.rstrip("/") + "/" + urllib.parse.quote(part["file"])
        )
    else:
        if "://" in source:
            raise ValueError("Use an HTTPS URL or a local directory")
        origin = (Path(source) / part["file"]).open("rb")
    with origin, tmp.open("wb") as target:
        shutil.copyfileobj(origin, target, length=2**20)
    if tmp.stat().st_size != part["bytes"] or checksum(tmp) != part["sha256"]:
        raise ValueError(f"Download checksum mismatch: {tmp}")
    tmp.replace(path)
    return path


def install_group(record, source, cache, output):
    expected = {row["path"]: row for row in record["files"]}
    if len(expected) != len(record["files"]):
        raise ValueError("Duplicate manifest paths")
    root = output.resolve()
    paths = {name: installed_path(name) for name in expected}
    if len(set(paths.values())) != len(paths):
        raise ValueError("Duplicate installation paths")
    for name in expected:
        dest = output / paths[name]
        if not dest.resolve().is_relative_to(root):
            raise ValueError("Artifact path escapes output directory")
    parts = [acquire(part, source, cache) for part in record["parts"]]
    seen = set()
    with (
        JoinedParts(parts) as stream,
        tarfile.open(fileobj=stream, mode="r|gz") as archive,
    ):
        for entry in archive:
            if not entry.isfile() or entry.name not in expected or entry.name in seen:
                raise ValueError(f"Unexpected archive entry: {entry.name}")
            seen.add(entry.name)
            row = expected[entry.name]
            if entry.size != row["bytes"]:
                raise ValueError("Archive member size mismatch")
            dest = output / paths[entry.name]
            if dest.exists():
                if dest.is_symlink() or checksum(dest) != row["sha256"]:
                    raise ValueError(f"Refusing to replace existing artifact: {dest}")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".partial")
            with archive.extractfile(entry) as member, tmp.open("wb") as target:
                shutil.copyfileobj(member, target, length=2**20)
            if checksum(tmp) != row["sha256"]:
                raise ValueError(f"Artifact checksum mismatch: {entry.name}")
            tmp.replace(dest)
    if seen != set(expected):
        raise ValueError("Archive missing declared files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--source",
        help="Downloaded parts directory or HTTPS asset base URL",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if manifest["schema"] != "msagg-artifacts-v1":
        raise ValueError("Unsupported manifest schema")
    if args.list:
        for name, group in manifest["groups"].items():
            print(name, len(group["files"]), sum(p["bytes"] for p in group["parts"]))
        return
    if not all([args.source, args.output, args.cache]):
        parser.error("Installation requires --source, --output and --cache")
    groups = args.groups or list(manifest["groups"])
    for name in groups:
        if name not in manifest["groups"]:
            raise ValueError(f"Unknown group: {name}")
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in groups:
        install_group(manifest["groups"][name], args.source, args.cache, args.output)
        print(f"Verified and installed {name}", flush=True)


if __name__ == "__main__":
    main()
