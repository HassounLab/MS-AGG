"""Build checksummed, multipart artifact bundles from an explicit file plan."""

import argparse, hashlib, json, tarfile, gzip, re
from pathlib import Path, PurePosixPath


class Parts:
    def __init__(self, root, name, limit):
        self.root = root
        self.name = name
        self.limit = limit
        self.parts = []
        self.stream = None
        self.size = 0

    def write(self, data):
        total = len(data)
        while data:
            if self.stream is None:
                self.path = self.root / f"{self.name}.tar.gz.part{len(self.parts):03d}"
                self.stream = self.path.open("xb")
                self.sha = hashlib.sha256()
                self.size = 0
            block = data[: self.limit - self.size]
            self.stream.write(block)
            self.sha.update(block)
            self.size += len(block)
            data = data[len(block) :]
            if self.size == self.limit:
                self.close_part()
        return total

    def close_part(self):
        if self.stream:
            self.stream.close()
            self.parts.append(
                dict(file=self.path.name, bytes=self.size, sha256=self.sha.hexdigest())
            )
            self.stream = None

    def flush(self):
        if self.stream:
            self.stream.flush()


class Reader:
    def __init__(self, stream):
        self.stream = stream
        self.sha = hashlib.sha256()

    def read(self, n=-1):
        data = self.stream.read(n)
        self.sha.update(data)
        return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--part-mib", type=int, default=512)
    a = p.parse_args()
    if a.part_mib < 1:
        raise ValueError("part-mib must be positive")
    plan = json.loads(a.plan.read_text())
    a.output.mkdir(parents=True, exist_ok=True)
    groups = {}
    targets = set()
    for row in plan["files"]:
        for name in ["source", "path"]:
            q = PurePosixPath(row[name])
            if q.is_absolute() or ".." in q.parts or not q.parts:
                raise ValueError(f"Invalid artifact path: {row[name]}")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", row["group"]):
            raise ValueError("Invalid group name")
        if row["path"] in targets:
            raise ValueError(f"Duplicate artifact destination: {row['path']}")
        targets.add(row["path"])
        groups.setdefault(row["group"], []).append(row)
    catalog = dict(schema="msagg-artifacts-v1", version=plan["version"], groups={})
    for name, rows in sorted(groups.items()):
        complete = a.output / (name + ".json")
        if complete.exists():
            record = json.loads(complete.read_text())
            if (
                record["plan_sha256"]
                != hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
            ):
                raise ValueError(f"Completed group has a different plan: {name}")
            catalog["groups"][name] = record
            continue
        writer = Parts(a.output, name, a.part_mib * 2**20)
        files = []
        with (
            gzip.GzipFile(
                fileobj=writer, mode="wb", compresslevel=1, mtime=0
            ) as compressed,
            tarfile.open(fileobj=compressed, mode="w|") as tar,
        ):
            for row in rows:
                source = a.root / row["source"]
                if (
                    not source.is_file()
                    or source.is_symlink()
                    or not source.resolve().is_relative_to(a.root.resolve())
                ):
                    raise ValueError(f"Invalid source file: {source}")
                entry = tar.gettarinfo(str(source), arcname=row["path"])
                if entry.size != row["bytes"]:
                    raise ValueError(f"Source size changed: {source}")
                entry.uid = entry.gid = 0
                entry.uname = entry.gname = ""
                entry.mode = 0o644
                entry.mtime = 0
                with source.open("rb") as stream:
                    reader = Reader(stream)
                    tar.addfile(entry, reader)
                files.append(
                    dict(
                        path=row["path"],
                        bytes=entry.size,
                        sha256=reader.sha.hexdigest(),
                    )
                )
        writer.close_part()
        record = dict(
            parts=writer.parts,
            files=files,
            plan_sha256=hashlib.sha256(
                json.dumps(rows, sort_keys=True).encode()
            ).hexdigest(),
        )
        complete.write_text(json.dumps(record, indent=2) + "\n")
        catalog["groups"][name] = record
        print(name, len(files), sum(v["bytes"] for v in writer.parts), flush=True)
    (a.output / "artifacts.json").write_text(json.dumps(catalog, indent=2) + "\n")
    (a.output / "SHA256SUMS").write_text(
        "".join(
            f"{v['sha256']}  {v['file']}\n"
            for g in catalog["groups"].values()
            for v in g["parts"]
        )
    )


if __name__ == "__main__":
    main()
