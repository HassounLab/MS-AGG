"""Convert a retained checkpoint into the portable msagg predict format."""

import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from msagg.data import sha256


def convert(source, output, algorithm, features):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if not features or len(features) != len(set(features)):
        raise ValueError("Provide the checkpoint's ordered, unique feature names")
    parameters = {}
    payload = None
    if algorithm in {"pointwise", "pairwise"}:
        with np.load(source, allow_pickle=False) as z:
            payload = {
                "mean": z["mu"],
                "scale": z["sd"],
                "coef": z["coef"],
                "intercept": z["intercept"],
            }
        if (
            payload["coef"].shape != (1, len(features))
            or payload["mean"].shape != (len(features),)
            or payload["scale"].shape != (len(features),)
        ):
            raise ValueError("Linear checkpoint dimensions do not match features")
        if (
            not all(np.isfinite(v).all() for v in payload.values())
            or (payload["scale"] <= 0).any()
        ):
            raise ValueError("Invalid linear checkpoint")
    elif algorithm == "mlp":
        if (source / "weights.npz").is_file():
            with np.load(source / "weights.npz", allow_pickle=False) as z:
                payload = {key: z[key] for key in z.files}
        else:
            import torch

            state = torch.load(
                source / "model.pt", map_location="cpu", weights_only=True
            )
            payload = {
                key: value.detach().cpu().numpy() for key, value in state.items()
            }
        if payload["0.weight"].shape[1] != len(features):
            raise ValueError("MLP input dimension does not match features")
        parameters["hidden_units"] = int(payload["0.weight"].shape[0])
        with np.load(source / "normalization.npz", allow_pickle=False) as z:
            mean = z["mean"]
            scale = z["scale"] if "scale" in z else z["std"]
        if (
            mean.shape != (len(features),)
            or scale.shape != mean.shape
            or (scale <= 0).any()
        ):
            raise ValueError("Invalid MLP normalization")
    elif algorithm == "lambdamart":
        import lightgbm as lgb

        if lgb.Booster(model_file=str(source / "model.txt")).num_feature() != len(
            features
        ):
            raise ValueError("Tree feature dimension mismatch")
    elif algorithm == "yetirank":
        from catboost import CatBoostRanker

        model = CatBoostRanker().load_model(str(source / "model.cbm"))
        if len(model.feature_names_) != len(features):
            raise ValueError("Tree feature dimension mismatch")
    else:
        raise ValueError(algorithm)
    output.mkdir(parents=True)
    if algorithm in {"pointwise", "pairwise"}:
        np.savez_compressed(output / "linear.npz", **payload)
    elif algorithm == "mlp":
        np.savez_compressed(output / "weights.npz", **payload)
        np.savez_compressed(output / "normalization.npz", mean=mean, scale=scale)
    else:
        name = "model.txt" if algorithm == "lambdamart" else "model.cbm"
        shutil.copyfile(source / name, output / name)
    hashes = {p.name: sha256(p) for p in output.iterdir()}
    metadata = dict(
        algorithm=algorithm,
        features=features,
        config={"parameters": parameters},
        model_file_hashes=hashes,
        imported=True,
    )
    (output / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--algorithm",
        choices=["pointwise", "pairwise", "mlp", "lambdamart", "yetirank"],
        required=True,
    )
    p.add_argument(
        "--features",
        type=Path,
        required=True,
        help="JSON array of ordered checkpoint feature names",
    )
    a = p.parse_args()
    convert(a.source, a.output, a.algorithm, json.loads(a.features.read_text()))


if __name__ == "__main__":
    main()
