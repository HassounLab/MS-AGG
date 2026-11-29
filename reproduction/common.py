"""Artifact I/O and retained formula scoring conventions."""

import hashlib
import json
from pathlib import Path
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def metrics(data, scores):
    canonical, connectivity, top1 = [], [], []
    for i, (a, b) in enumerate(zip(data["offsets"][:-1], data["offsets"][1:])):
        qi = int(data["original_query_ids"][i])
        jitter = np.random.default_rng(qi * 13).random(b - a) * 1e-9
        order = np.argsort(scores[a:b] + jitter)[::-1]
        rc = np.flatnonzero(
            data["candidate_smiles"][a:b][order] == data["reference_smiles"][i]
        )
        rk = np.flatnonzero(
            data["candidate_keys"][a:b][order] == data["reference_keys"][i]
        )
        assert len(rc) and len(rk), "Formula reference must be present"
        canonical.append(int(rc[0]) + 1)
        connectivity.append(int(rk[0]) + 1)
        top1.append(a + int(order[0]))

    def summary(r):
        r = np.asarray(r)
        return {
            **{f"h{k}": float(np.mean(r <= k) * 100) for k in [1, 5, 10, 20]},
            "mrr": float(np.mean(1.0 / r) * 100),
        }

    return {
        "canonical_smiles": summary(canonical),
        "connectivity_2d": summary(connectivity),
    }, {
        "rank_canonical": np.asarray(canonical),
        "rank_2d": np.asarray(connectivity),
        "top1_row": np.asarray(top1),
        "top1_smiles": data["candidate_smiles"][top1],
        "reference_smiles": data["reference_smiles"],
        "reference_keys": data["reference_keys"],
        "query_ids": data["query_ids"],
        "original_query_ids": data["original_query_ids"],
    }
