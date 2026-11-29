"""The sixteen derived candidate features, using retained neighborhood definitions."""

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Avalon import pyAvalonTools

FEATURES = [
    "s_r3",
    "s_r2",
    "s_av",
    "s_ap",
    "pn_msn",
    "pn_msn_spec",
    "s_anchor_max",
    "s_anchor_posw",
    "nn_max_K10",
    "nn_max_K30",
    "nn_max_K100",
    "nn_mean_K100",
    "joint_spec_max",
    "joint_mol_max",
    "joint_mol_wmean",
    "joint_mol_top3",
]


class ReferenceLibrary(dict):
    """Keep reusable reference tensors on the scoring device across queries."""

    def __init__(self, arrays, cache=True):
        super().__init__(arrays)
        self.cache = {} if cache else None


def library_tensor(library, name, dtype, device):
    cache = getattr(library, "cache", None)
    key = (name, dtype, str(device))
    if cache is not None and key in cache:
        return cache[key]
    value = torch.as_tensor(np.asarray(library[name]), dtype=dtype, device=device)
    if cache is not None:
        cache[key] = value
    return value


def fingerprints(smiles):
    molecules = [Chem.MolFromSmiles(s) for s in smiles]
    if any(m is None for m in molecules):
        raise ValueError("Invalid candidate SMILES")
    makers = dict(
        r3=lambda m: AllChem.GetMorganFingerprintAsBitVect(
            m, 3, nBits=8192, useChirality=False
        ),
        r2=lambda m: AllChem.GetMorganFingerprintAsBitVect(
            m, 2, nBits=2048, useChirality=False
        ),
        av=lambda m: pyAvalonTools.GetAvalonFP(m, nBits=4096),
        ap=lambda m: AllChem.GetHashedAtomPairFingerprintAsBitVect(m, nBits=2048),
        r24=lambda m: AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=4096),
    )
    return {
        name: np.stack([np.asarray(make(m), dtype=np.float32) for m in molecules])
        for name, make in makers.items()
    }


def tanimoto(a, b):
    intersection = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - intersection
    return np.divide(
        intersection, union, out=np.zeros_like(intersection), where=union > 1e-8
    )


def half_tanimoto(a, b):
    intersection = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - intersection
    return torch.where(
        union > 0.5, intersection / union.clamp(min=1), torch.zeros_like(intersection)
    )


@torch.inference_mode()
def query_neighbors(embedding, predicted_r3, library, device="cpu"):
    """Retrieve fixed-size molecular, spectral, and unique-molecule neighborhoods."""
    q = torch.as_tensor(embedding, dtype=torch.float32, device=device)
    mol = library_tensor(library, "mol_r3", torch.float16, device)
    pred = torch.as_tensor(predicted_r3, dtype=torch.float16, device=device)
    cos = (pred @ mol.T).float() / (
        (pred.float().square().sum().sqrt() + 1e-8)
        * (mol.float().square().sum(1).sqrt() + 1e-8)
    )
    molecular = mol[cos.topk(100).indices].float().cpu().numpy()
    del mol, cos
    msn = library_tensor(library, "msn_embeddings", torch.float32, device)
    idx = (q @ msn.T).topk(500).indices[:100].cpu().numpy()
    spectral = np.asarray(library["msn_r3"][idx], dtype=np.float32)
    del msn
    pool = library_tensor(library, "pool_embeddings", torch.float32, device)
    cos = (q @ pool.T) / (
        (q.square().sum().sqrt() + 1e-8) * (pool.square().sum(1).sqrt() + 1e-8)
    )
    values, indices = cos.topk(400)
    seen, mols, sims = set(), [], []
    for index, value in zip(indices.cpu().numpy(), values.cpu().numpy()):
        mid = int(library["pool_molecule_ids"][index])
        if mid not in seen:
            seen.add(mid)
            mols.append(mid)
            sims.append(value)
        if len(mols) == 100:
            break
    while len(mols) < 100:
        mols.append(mols[-1])
        sims.append(sims[-1])
    return (
        molecular,
        spectral,
        np.asarray(library["pool_r3"][mols], dtype=np.float32),
        np.asarray(sims, dtype=np.float32),
    )


@torch.inference_mode()
def score_candidates(
    candidate_fps,
    prediction,
    embedding,
    library,
    neighbors,
    device="cpu",
    chunk_size=1024,
):
    """Score candidates without reading a reference identity or a reference formula."""
    result = {}
    for name in ["r3", "r2", "av", "ap"]:
        a, b = candidate_fps[name], prediction[name]
        intersection = np.minimum(a, b).sum(1)
        union = np.maximum(a, b).sum(1)
        result["s_" + name] = np.divide(
            intersection, union, out=np.zeros_like(intersection), where=union > 1e-8
        )
    mol, msn, pool, similarity = neighbors
    candidates = candidate_fps["r3"]
    result["pn_msn"] = tanimoto(candidates, mol).max(1)
    result["pn_msn_spec"] = tanimoto(candidates, msn).max(1)
    # Match integer intersections in the retained spectral-pool implementation.
    intersection = pool.astype(np.uint16) @ candidates.T.astype(np.uint16)
    union = (
        pool.sum(1)[:, None]
        + candidates.sum(1)[None, :].astype(np.uint16)
        - intersection
    )
    tan = intersection.astype(np.float32) / np.where(union > 0, union, 1).astype(
        np.float32
    )
    for k in [10, 30, 100]:
        result[f"nn_max_K{k}"] = tan[:k].max(0)
    result["nn_mean_K100"] = tan[:100].mean(0)
    train_fps = library_tensor(library, "train_r24", torch.float16, device)
    train_spec = library_tensor(library, "train_embeddings", torch.float32, device)
    ids = library_tensor(library, "train_molecule_ids", torch.long, device)
    representatives = np.asarray(library["train_representatives"])
    unique = train_fps[torch.as_tensor(representatives, device=device)]
    q = torch.as_tensor(embedding, device=device, dtype=torch.float32)
    mol_cos = torch.full((len(representatives),), -1e9, device=device)
    mol_cos.scatter_reduce_(0, ids, train_spec @ q, reduce="amax", include_self=False)
    mol_cos = torch.where(mol_cos > -1e8, mol_cos, torch.zeros_like(mol_cos))
    pooled = torch.as_tensor(pool, device=device, dtype=torch.float16)
    spec_sim = torch.as_tensor(similarity, device=device, dtype=torch.float32)
    blocks = {
        name: []
        for name in [
            "s_anchor_max",
            "s_anchor_posw",
            "joint_mol_max",
            "joint_mol_wmean",
            "joint_mol_top3",
            "joint_spec_max",
        ]
    }
    for start in range(0, len(candidates), chunk_size):
        stop = start + chunk_size
        c24 = torch.as_tensor(
            candidate_fps["r24"][start:stop], device=device, dtype=torch.float16
        )
        weights, indices = half_tanimoto(c24, train_fps).topk(20, dim=-1)
        weights = weights.float()
        cos = (train_spec[indices] * q[None, None, :]).sum(-1)
        blocks["s_anchor_max"].append(cos.max(1).values.cpu().numpy())
        normalized = weights / weights.sum(1, keepdim=True).clamp(min=1e-8)
        blocks["s_anchor_posw"].append(
            (cos.clamp(min=0) * normalized).sum(1).cpu().numpy()
        )
        weights, indices = half_tanimoto(c24, unique).float().topk(20, dim=-1)
        joint = weights * mol_cos[indices]
        blocks["joint_mol_max"].append(joint.max(1).values.cpu().numpy())
        normalized = weights / weights.sum(1, keepdim=True).clamp(min=1e-8)
        blocks["joint_mol_wmean"].append((joint * normalized).sum(1).cpu().numpy())
        blocks["joint_mol_top3"].append(
            joint.topk(3, dim=1).values.mean(1).cpu().numpy()
        )
        c3 = torch.as_tensor(candidates[start:stop], device=device, dtype=torch.float16)
        blocks["joint_spec_max"].append(
            (half_tanimoto(c3, pooled).float() * spec_sim[None, :])
            .max(1)
            .values.cpu()
            .numpy()
        )
    for name, values in blocks.items():
        result[name] = np.concatenate(values).astype(np.float32)
    return np.stack([result[name] for name in FEATURES], axis=1)
