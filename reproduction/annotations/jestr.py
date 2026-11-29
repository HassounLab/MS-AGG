"""Score JSONL candidate pools with retained JESTR encoders."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from msagg.features.spectra import read_mgf
from msagg.data import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        required=True,
        help="JESTR source containing models.py, dataset.py and utils.py",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="MSGym checkpoint folder or SV Lightning checkpoint",
    )
    p.add_argument("--params", type=Path, help="MSGym model YAML")
    p.add_argument(
        "--benchmark", choices=["massspecgym", "spectraverse"], required=True
    )
    p.add_argument("--mgf", type=Path, required=True)
    p.add_argument("--fold", choices=["val", "test"])
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=256)
    a = p.parse_args()
    if a.batch_size < 1:
        p.error("batch-size must be positive")
    if a.output.exists():
        raise FileExistsError(a.output)
    sys.path.insert(0, str(a.source.resolve()))
    import torch
    import dgl
    from dgllife import utils as graph_utils
    from rdkit import Chem
    from models import MolEnc, SpecEncMLP_BIN
    from dataset import get_atom_featurizer, get_bond_featurizer
    from utils import get_ms_array

    sv = a.benchmark == "spectraverse"
    if sv:
        saved = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        hp, state = saved["hyper_parameters"], saved["state_dict"]
        fields = [
            "gnn_dropout",
            "gnn_channels",
            "gnn_type",
            "attn_heads",
            "gnn_hidden_dim",
            "final_embedding_dim",
            "fc_dropout",
            "element_list",
            "atom_feature",
            "bond_feature",
            "max_mz",
            "bin_width",
        ]
        params = {k: hp[k] for k in fields}
        params["aggregator"] = "sum"
        width = state["mol_enc_model.GNN.gnn_layers.0.graph_conv.weight"].shape[0]
        mol_state = {
            k.removeprefix("mol_enc_model."): v
            for k, v in state.items()
            if k.startswith("mol_enc_model.")
        }
        spec_state = {
            k.removeprefix("spec_enc_model."): v
            for k, v in state.items()
            if k.startswith("spec_enc_model.")
        }
        hashes = {a.checkpoint.name: sha256(a.checkpoint)}
    else:
        if a.params is None:
            p.error("--params is required for MassSpecGym")
        import yaml

        params = yaml.safe_load(a.params.read_text())
        params["element_list"] = [
            "H",
            "C",
            "O",
            "N",
            "P",
            "S",
            "Cl",
            "F",
            "Br",
            "I",
            "Si",
            "B",
            "As",
            "Se",
        ]
        params["max_mz"], params["bin_width"] = 1000, 1
        width = 78
        mol_state = torch.load(
            a.checkpoint / "mol_enc_best.pt", map_location="cpu", weights_only=False
        )
        spec_state = torch.load(
            a.checkpoint / "spec_enc_best.pt", map_location="cpu", weights_only=False
        )
        hashes = {
            n: sha256(a.checkpoint / n) for n in ["mol_enc_best.pt", "spec_enc_best.pt"]
        }
        hashes["params"] = sha256(a.params)
    molecule_encoder = MolEnc(params, in_dim=width)
    spectrum_encoder = SpecEncMLP_BIN(
        params, bin_size=int(params["max_mz"] // params["bin_width"])
    )
    missing, unexpected = molecule_encoder.load_state_dict(mol_state, strict=False)
    allowed = (
        {"W_out1.weight", "W_out1.bias", "W_out2.weight", "W_out2.bias"}
        if sv
        else set()
    )
    if set(missing) - allowed or unexpected:
        raise ValueError(f"JESTR molecule checkpoint mismatch: {missing}, {unexpected}")
    spectrum_encoder.load_state_dict(spec_state, strict=True)
    molecule_encoder.to(a.device).eval()
    spectrum_encoder.to(a.device).eval()
    atom = get_atom_featurizer(params["atom_feature"], params["element_list"])
    bond = get_bond_featurizer(params["bond_feature"], True)
    pools = [json.loads(s) for s in a.candidates.read_text().splitlines() if s.strip()]
    by_id = {str(row["query_id"]): row for row in pools}
    if len(by_id) != len(pools):
        raise ValueError("Duplicate candidate query ID")
    molecules = sorted({s for row in pools for s in row["canons"]})
    embeddings, invalid = {}, set()
    batch_smiles, graphs = [], []

    def flush():
        if not graphs:
            return
        graph = dgl.batch(graphs).to(a.device)
        with torch.no_grad():
            values = molecule_encoder(graph, graph.ndata["h"].float()).cpu().numpy()
        embeddings.update(zip(batch_smiles, values))
        batch_smiles.clear()
        graphs.clear()

    for smiles in molecules:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or (
                sv
                and (
                    mol.GetNumAtoms() < 2
                    or any(
                        x.GetSymbol() not in params["element_list"]
                        for x in mol.GetAtoms()
                    )
                )
            ):
                raise ValueError("Unsupported molecule")
            graph = graph_utils.mol_to_bigraph(
                mol,
                node_featurizer=atom,
                edge_featurizer=bond,
                add_self_loop=True,
                num_virtual_nodes=0,
            )
            if graph is None or graph.num_nodes() == 0:
                raise ValueError("Empty graph")
        except Exception:
            invalid.add(smiles)
            continue
        batch_smiles.append(smiles)
        graphs.append(graph)
        if len(graphs) >= a.batch_size:
            flush()
    flush()
    # SV retained invalid candidates as missing; require explicit handling rather
    # than silently inventing a finite replacement in this upstream adapter.
    if sv and invalid:
        raise ValueError(
            f"{len(invalid)} unsupported SV candidates; preserve and resolve missing-score handling before feature export"
        )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    tmp = a.output.with_suffix(a.output.suffix + ".partial")
    with tmp.open("x") as out, torch.no_grad():
        for spectrum in read_mgf(a.mgf, a.fold):
            ident = spectrum["query_id"]
            if ident not in by_id:
                continue
            if ident in seen:
                raise ValueError("Duplicate spectrum query ID")
            seen.add(ident)
            intensity = spectrum["intensity"] * (1 if sv else 999.0)
            peaks = np.column_stack([intensity, spectrum["mz"]]).astype(np.float32)
            binned = get_ms_array(
                peaks, "log10over3", params["max_mz"], params["bin_width"]
            )
            q = (
                spectrum_encoder(
                    torch.from_numpy(np.asarray(binned, dtype=np.float32))
                    .unsqueeze(0)
                    .to(a.device),
                    None,
                    None,
                    None,
                )
                .cpu()
                .numpy()[0]
            )
            raw_q = q.copy()
            q /= np.linalg.norm(q) + 1e-9
            row = by_id[ident]
            values = np.zeros(len(row["canons"]), dtype=np.float32)
            indices = [i for i, s in enumerate(row["canons"]) if s in embeddings]
            if indices:
                matrix = np.stack([embeddings[row["canons"][i]] for i in indices])
                if sv:
                    values[indices] = (matrix @ raw_q) / (
                        (np.linalg.norm(matrix, axis=1) + 1e-12)
                        * (np.linalg.norm(raw_q) + 1e-12)
                    )
                else:
                    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9
                    values[indices] = matrix @ q
            out.write(
                json.dumps(
                    dict(query_id=ident, canons=row["canons"], scores=values.tolist()),
                    allow_nan=False,
                )
                + "\n"
            )
    if seen != set(by_id):
        raise ValueError(f"{len(set(by_id) - seen)} candidate queries missing from MGF")
    tmp.replace(a.output)
    a.output.with_suffix(".manifest.json").write_text(
        json.dumps(
            dict(
                checkpoints=hashes,
                mgf_sha256=sha256(a.mgf),
                candidate_sha256=sha256(a.candidates),
                unsupported_candidates=sorted(invalid),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
