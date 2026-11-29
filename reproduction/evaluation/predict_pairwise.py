"""Fit a manuscript pairwise ranker and save per-query test predictions."""

import argparse
import os
import sys
from pathlib import Path
import numpy as np
from reproduction.training.linear_pairwise import formula, mass, decoy, sv


def run(setting, seed, data_root):
    if setting.startswith("sv_"):
        return sv.run(seed, data_root, setting[3:])
    return {"formula": formula, "mass": mass, "decoy": decoy}[setting].run(
        seed, data_root
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "setting", choices=["mass", "formula", "decoy", "sv_pubchem", "sv_decoy"]
    )
    parser.add_argument("seed", type=int)
    parser.add_argument(
        "--data-root", type=Path, default=os.environ.get("MSAGG_DATA_ROOT")
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.data_root is None:
        parser.error("Provide --data-root or MSAGG_DATA_ROOT")
    output = args.output or Path(f"{args.setting}_pair_{args.seed}.npz")
    if output.exists():
        raise FileExistsError(output)
    result = run(args.setting, args.seed, args.data_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **result["predictions"])


if __name__ == "__main__":
    main()
