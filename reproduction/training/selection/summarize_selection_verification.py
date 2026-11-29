#!/usr/bin/env python3
"""Apply the frozen selection rule once every declared validation fit completes."""

import argparse
import json
from pathlib import Path
import numpy as np
from msagg.selection import FAMILY_ORDER
from reproduction.common import digest, write
from reproduction.training.selection.run_selection_verification import rank_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    root = args.root
    protocol = json.loads((root / "protocol.json").read_text())
    if set(protocol["algorithm_order"]) - set(FAMILY_ORDER):
        raise ValueError("Selection protocol includes an ineligible MS-AGG ranker")
    ph = digest(root / "protocol.json")
    required = [
        root / "runs" / setting / alg / f"seed_{seed}" / "complete.json"
        for setting in protocol["settings"]
        for alg in protocol["algorithm_order"]
        for seed in protocol["seeds"]
    ]
    missing = [str(f.relative_to(root)) for f in required if not f.exists()]
    if missing:
        raise RuntimeError("Incomplete declared selection fits: " + ", ".join(missing))
    dest = root / "selection"
    dest.mkdir(exist_ok=False)
    report = {
        "protocol_sha256": ph,
        "selection_rule": protocol["selection_rule"],
        "purpose": protocol["purpose"],
        "settings": {},
    }
    for setting in protocol["settings"]:
        rows = {}
        for alg in protocol["algorithm_order"]:
            score = None
            template = None
            seed_rows = []
            for seed in protocol["seeds"]:
                run = root / "runs" / setting / alg / f"seed_{seed}"
                m = json.loads((run / "complete.json").read_text())
                assert m["protocol_sha256"] == ph
                assert (m["setting"], m["algorithm"], m["seed"]) == (setting, alg, seed)
                assert m["prepared_input_sha256"] == digest(
                    root / "inputs" / setting / "complete.json"
                )
                assert m["script_sha256"] == digest(
                    Path(__file__).with_name("run_selection_verification.py")
                )
                for name, h in m["files"].items():
                    assert digest(run / name) == h, (run, name)
                with np.load(run / "predictions.npz", allow_pickle=False) as z:
                    v = {k: z[k] for k in z.files}
                if score is None:
                    score = np.zeros(len(v["scores"]), dtype=np.float64)
                    template = v
                else:
                    for k in [
                        "offsets",
                        "original_query_ids",
                        "labels_canonical",
                        "labels_2d",
                        "reference_keys",
                    ]:
                        assert np.array_equal(template[k], v[k]), k
                score += v["scores"]
                seed_rows.append(
                    {
                        "seed": seed,
                        "hit1_2d": m["metrics"]["hit1_2d"],
                        "hit1_canonical": m["metrics"]["hit1_canonical"],
                        "complete_sha256": digest(run / "complete.json"),
                    }
                )
            score /= len(protocol["seeds"])
            add = 7 if setting == "decoy" else 0
            rc, rk = rank_metrics(
                score,
                template["offsets"],
                template["original_query_ids"],
                template["labels_canonical"],
                template["labels_2d"],
                add,
            )
            output = dest / f"{setting}_{alg}_ensemble.npz"
            np.savez_compressed(
                output,
                scores=score,
                offsets=template["offsets"],
                rank_canonical=rc,
                rank_2d=rk,
                original_query_ids=template["original_query_ids"],
                reference_keys=template["reference_keys"],
            )
            rows[alg] = {
                "ensemble_hit1_2d": float((rk == 1).mean() * 100),
                "ensemble_hit1_canonical": float((rc == 1).mean() * 100),
                "mean_seed_hit1_2d": float(np.mean([r["hit1_2d"] for r in seed_rows])),
                "sd_seed_hit1_2d": float(
                    np.std([r["hit1_2d"] for r in seed_rows], ddof=1)
                ),
                "seeds": seed_rows,
                "ensemble_predictions_sha256": digest(output),
                "evaluation_queries": len(rk),
            }
        winner = max(
            protocol["algorithm_order"],
            key=lambda a: (
                rows[a]["ensemble_hit1_2d"],
                rows[a]["mean_seed_hit1_2d"],
                -protocol["algorithm_order"].index(a),
            ),
        )
        report["settings"][setting] = {"selected_ranker": winner, "rankers": rows}
        print(
            setting,
            winner,
            {a: round(r["ensemble_hit1_2d"], 4) for a, r in rows.items()},
            flush=True,
        )
    write(dest / "complete.json", report)


if __name__ == "__main__":
    main()
