"""Validated, pickle-free grouped candidate matrices."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Candidates:
    X: np.ndarray
    offsets: np.ndarray
    query_ids: np.ndarray
    candidate_keys: np.ndarray
    reference_keys: np.ndarray
    feature_names: np.ndarray

    def __post_init__(self):
        self.X = np.asarray(self.X, dtype=np.float32)
        offsets = np.asarray(self.offsets)
        if not np.issubdtype(offsets.dtype, np.integer):
            raise ValueError("Offsets must be integers")
        self.offsets = offsets.astype(np.int64)
        for field in ["query_ids", "candidate_keys", "reference_keys", "feature_names"]:
            value = np.asarray(getattr(self, field))
            if value.ndim != 1 or value.dtype.kind not in "US":
                raise ValueError(f"{field} must be a one-dimensional string array")
            setattr(self, field, value.astype(str))
        if self.X.ndim != 2 or not self.X.shape[0] or not self.X.shape[1]:
            raise ValueError("X must be a nonempty candidate-by-feature matrix")
        if np.isinf(self.X).any():
            raise ValueError("Infinite features are invalid; use NaN for missing values")
        n = len(self.query_ids)
        if (self.offsets.ndim != 1 or len(self.offsets) != n + 1 or self.offsets[0] != 0
                or self.offsets[-1] != len(self.X) or (np.diff(self.offsets) <= 0).any()):
            raise ValueError("Offsets must partition all rows into nonempty query groups")
        if len(set(self.query_ids)) != n or (self.query_ids == "").any():
            raise ValueError("Query IDs must be unique and nonempty")
        if len(self.candidate_keys) != len(self.X) or len(self.reference_keys) != n:
            raise ValueError("Structure-key lengths do not match query/candidate counts")
        if (self.candidate_keys == "").any():
            raise ValueError("Candidate keys must be nonempty")
        if (len(self.feature_names) != self.X.shape[1] or len(set(self.feature_names)) != self.X.shape[1]
                or (self.feature_names == "").any()):
            raise ValueError("Feature names must be unique and match the columns")

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(**{k: f[k] for k in cls.__dataclass_fields__})

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            np.savez_compressed(stream, **{k: getattr(self, k) for k in self.__dataclass_fields__})

    def groups(self):
        return zip(self.offsets[:-1], self.offsets[1:])

    def labels(self, require_reference=False):
        y = np.zeros(len(self.X), dtype=np.int32)
        for i, (a, b) in enumerate(self.groups()):
            y[a:b] = self.candidate_keys[a:b] == self.reference_keys[i]
            if require_reference and not y[a:b].any():
                raise ValueError(f"Reference absent from fitting query {self.query_ids[i]}")
        return y

    def select_features(self, names):
        if not names or len(set(names)) != len(names):
            raise ValueError("Select a nonempty list of unique feature names")
        lookup = {v: i for i, v in enumerate(self.feature_names)}
        try: cols = [lookup[n] for n in names]
        except KeyError as exc: raise ValueError(f"Missing feature {exc.args[0]}") from exc
        return Candidates(self.X[:, cols], self.offsets.copy(), self.query_ids.copy(),
                          self.candidate_keys.copy(), self.reference_keys.copy(), np.asarray(names))

    def subset(self, indices):
        indices = list(indices)
        if not indices: raise ValueError("A split cannot be empty")
        rows = np.concatenate([np.arange(self.offsets[i], self.offsets[i + 1]) for i in indices])
        sizes = [self.offsets[i + 1] - self.offsets[i] for i in indices]
        return Candidates(self.X[rows], np.r_[0, np.cumsum(sizes)], self.query_ids[indices],
                          self.candidate_keys[rows], self.reference_keys[indices], self.feature_names.copy())


def split(data, fraction, seed, unit):
    if not 0 < fraction < 1: raise ValueError("Validation fraction must be between 0 and 1")
    if unit not in {"molecule", "query"}: raise ValueError("Specify molecule or query splitting")
    keys = data.reference_keys if unit == "molecule" else data.query_ids
    if (keys == "").any(): raise ValueError("Split keys cannot be empty")
    units = np.unique(keys)
    if len(units) < 2: raise ValueError("At least two distinct splitting units are required")
    count = max(1, min(len(units) - 1, int(round(len(units) * fraction))))
    selected = set(np.random.default_rng(seed).permutation(units)[:count])
    valid = np.array([k in selected for k in keys])
    return data.subset(np.flatnonzero(~valid)), data.subset(np.flatnonzero(valid))


def cap_groups(data, cap, seed):
    """Training-only negative subsampling; retain every positive and fail if impossible."""
    if cap is None: return data
    if type(cap) is not int or cap < 1: raise ValueError("Group cap must be a positive integer")
    y = data.labels(require_reference=True)
    rng = np.random.default_rng(seed)
    rows, sizes = [], []
    for a, b in data.groups():
        indices = np.arange(a, b)
        if b - a > cap:
            pos, neg = indices[y[a:b] == 1], indices[y[a:b] == 0]
            if len(pos) > cap: raise ValueError("Positive candidates exceed the group cap")
            indices = np.sort(np.r_[pos, rng.choice(neg, cap - len(pos), replace=False)])
        rows.extend(indices)
        sizes.append(len(indices))
    rows = np.asarray(rows, dtype=int)
    return Candidates(data.X[rows], np.r_[0, np.cumsum(sizes)], data.query_ids.copy(),
                      data.candidate_keys[rows], data.reference_keys.copy(), data.feature_names.copy())
