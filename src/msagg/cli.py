"""Command-line interface. Every score file is tied to the input dataset hash."""
import argparse
import json
from pathlib import Path
import numpy as np
from .data import Candidates, sha256, split
from .metrics import evaluate, fuse
from .models import predict, train_model, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(prog="msagg")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["train", "predict", "evaluate", "fuse", "split", "inspect"]:
        p = commands.add_parser(name)
        p.add_argument("--data", type=Path, required=True)
        if name != "inspect": p.add_argument("--output", type=Path, required=True)
        if name == "train":
            p.add_argument("--config", type=Path, required=True)
            p.add_argument("--validation", type=Path)
        if name == "predict": p.add_argument("--model", type=Path, required=True)
        if name == "evaluate": p.add_argument("--scores", type=Path, required=True)
        if name in {"evaluate", "fuse", "split"}: p.add_argument("--seed", type=int, default=0)
        if name == "fuse":
            p.add_argument("--method", choices=["zmean", "global_zmean", "rankproduct", "rrf", "borda"], required=True)
            p.add_argument("--normalization-data", type=Path, help="Separate validation features for global z-mean")
        if name == "split":
            p.add_argument("--unit", choices=["molecule", "query"], required=True)
            p.add_argument("--fraction", type=float, default=0.1)
    args = parser.parse_args(argv)
    data = Candidates.load(args.data)
    if args.command == "inspect":
        print(json.dumps({"queries": len(data.query_ids), "candidates": len(data.X),
                          "features": data.feature_names.tolist(), "sha256": sha256(args.data)}, indent=2))
        return
    if args.output.exists(): raise FileExistsError(f"Output already exists: {args.output}")
    fingerprint = sha256(args.data)
    if args.command == "train":
        config = json.loads(args.config.read_text())
        validation = Candidates.load(args.validation) if args.validation else None
        inputs = {"fitting_data": fingerprint, "config": sha256(args.config)}
        if args.validation: inputs["validation_data"] = sha256(args.validation)
        train_model(data, config, args.output, validation, inputs)
    elif args.command == "split":
        train, valid = split(data, args.fraction, args.seed, args.unit)
        args.output.mkdir(parents=True)
        train.save(args.output / "train.npz")
        valid.save(args.output / "validation.npz")
        write_json(args.output / "split.json", {"input_sha256": fingerprint, "unit": args.unit,
                  "validation_fraction_requested": args.fraction, "seed": args.seed,
                  "train_queries": len(train.query_ids), "validation_queries": len(valid.query_ids),
                  "train_sha256": sha256(args.output / "train.npz"),
                  "validation_sha256": sha256(args.output / "validation.npz")})
    elif args.command in {"predict", "fuse"}:
        scores = predict(data, args.model) if args.command == "predict" else fuse(data, args.method, args.seed, normalization_data=Candidates.load(args.normalization_data) if args.normalization_data else None)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        provenance = {"dataset_sha256": fingerprint, "operation": args.command}
        if args.command == "predict": provenance["model_metadata_sha256"] = sha256(args.model / "model.json")
        else:
            provenance.update(method=args.method, seed=args.seed)
            if args.normalization_data:
                provenance["normalization_data_sha256"] = sha256(args.normalization_data)
        with args.output.open("wb") as stream:
            np.savez_compressed(stream, scores=scores, query_ids=data.query_ids, metadata=json.dumps(provenance))
    else:
        with np.load(args.scores, allow_pickle=False) as f:
            provenance = json.loads(str(f["metadata"]))
            if provenance["dataset_sha256"] != fingerprint or not np.array_equal(f["query_ids"], data.query_ids):
                raise ValueError("Score file belongs to a different dataset or query ordering")
            metrics = evaluate(data, f["scores"], args.seed)
        metrics["score_provenance"] = provenance
        metrics["scores_sha256"] = sha256(args.scores)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, metrics)


if __name__ == "__main__":
    main()
