"""Fit preselected configurations across seeds and report individual-model metrics.

This command does not select models using the final test set or average their scores.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from .data import Candidates, sha256
from .metrics import evaluate
from .models import check_validation, predict, train_model, write_json


def check_test_separation(fitting, test):
    if set(fitting.query_ids) & set(test.query_ids):
        raise ValueError("Fitting/selection and final-test query IDs overlap")
    if set(fitting.reference_keys) & set(test.reference_keys):
        raise ValueError("Fitting/selection and final-test reference molecules overlap")
    if (test.reference_keys == "").any():
        raise ValueError("Final-test evaluation requires reference keys")


def summarize(reports):
    counts = {(r["n_queries"], r["n_reference_present"]) for r in reports}
    if len(counts) != 1:
        raise ValueError("Per-seed evaluation populations differ")
    summary = {}
    for population in ["all_queries", "reference_present_queries"]:
        if reports[0][population] is None:
            summary[population] = None
            continue
        summary[population] = {}
        for metric in reports[0][population]:
            values = [r[population][metric] for r in reports]
            summary[population][metric] = {
                "per_seed": values, "mean": float(np.mean(values)),
                "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            }
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--validation", type=Path)
    p.add_argument("--test", required=True, type=Path)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 42, 2024])
    p.add_argument("--tie-seed", type=int, default=0)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args(argv)
    if args.output.exists(): raise FileExistsError(args.output)
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds):
        raise ValueError("Seeds must be distinct unsigned 32-bit integers")
    config = json.loads(args.config.read_text())
    fitting, test = Candidates.load(args.train), Candidates.load(args.test)
    validation = Candidates.load(args.validation) if args.validation else None
    features = config.get("features", fitting.feature_names.tolist())
    fitting, test = fitting.select_features(features), test.select_features(features)
    fitting.labels(True)
    check_test_separation(fitting, test)
    if validation is not None:
        validation = validation.select_features(features)
        check_validation(fitting, validation, config.get("allow_validation_molecule_overlap", False))
        check_test_separation(validation, test)
    if config.get("early_stopping_rounds", 0) and validation is None:
        raise ValueError("Early stopping requires an explicit validation set")
    inputs = {"fitting_data": sha256(args.train), "test_data": sha256(args.test),
              "config": sha256(args.config)}
    if args.validation: inputs["validation_data"] = sha256(args.validation)
    args.output.mkdir(parents=True)
    reports = []
    for seed in args.seeds:
        current = copy.deepcopy(config)
        current["seed"] = seed
        run = args.output / f"seed_{seed}"
        train_model(fitting, current, run, validation, inputs)
        scores = predict(test, run)
        provenance = {"dataset_sha256": inputs["test_data"], "operation": "predict",
                      "model_metadata_sha256": sha256(run / "model.json")}
        np.savez_compressed(run / "scores.npz", scores=scores, query_ids=test.query_ids,
                            metadata=json.dumps(provenance))
        report = evaluate(test, scores, args.tie_seed)
        report["score_provenance"] = provenance
        report["scores_sha256"] = sha256(run / "scores.npz")
        write_json(run / "metrics.json", report)
        reports.append(report)
    write_json(args.output / "summary.json", {
        "seeds": args.seeds, "tie_seed": args.tie_seed, "input_hashes": inputs,
        "aggregation": "mean and sample standard deviation of individual-model metrics; no ensemble",
        "metric_units": "percent", "n_queries": reports[0]["n_queries"],
        "n_reference_present": reports[0]["n_reference_present"],
        "metrics": summarize(reports),
    })


if __name__ == "__main__": main()
