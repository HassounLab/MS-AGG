"""Synthetic software fixture only. No experimental or manuscript results."""
from pathlib import Path
import numpy as np
from msagg.data import Candidates

out = Path("data/toy.npz")
if out.exists(): raise FileExistsError(out)
rng = np.random.default_rng(42)
features, keys, references = [], [], []
for i in range(30):
    correct = i % 4
    x = rng.normal(size=(4, 3))
    x[correct, 0] += 2
    x[correct, 1] += 1
    features.append(x)
    candidates = [f"toy-{i}-{j}" for j in range(4)]
    keys.extend(candidates)
    references.append(candidates[correct])
Candidates(np.vstack(features), np.arange(0, 121, 4), np.asarray([f"q{i}" for i in range(30)]),
           np.asarray(keys), np.asarray(references), np.asarray(["score_a", "score_b", "score_c"])).save(out)
print(out)
