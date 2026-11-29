"""Reproduce the paired Spectraverse Hit@1 comparisons from query-level outcomes."""
import argparse
from pathlib import Path

import numpy as np

from reproduction.common import write
from reproduction.statistics.analyze_primary_msgym import paired


def compare(path):
    with np.load(path, allow_pickle=False) as data:
        ids = data["ids"]
        if ids.ndim != 1 or np.unique(ids).size != len(ids):
            raise ValueError("Expected one observation per test query")
        model = data["model"]
        keys = data["keys"]
        if model.shape != ids.shape or not np.isin(model, np.arange(5) / 4).all():
            raise ValueError("Expected mean Hit@1 across the four selected-model runs")
        comparisons = {}
        for name in ("FLARE_input", "within"):
            baseline = data[name]
            if not np.isin(baseline, (0, 1)).all():
                raise ValueError(f"Expected binary outcomes for {name}")
            stats, _ = paired(model, baseline, keys, 20261101, 2000, 10000)
            comparisons[name] = stats
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, compare(args.vectors))


if __name__ == "__main__":
    main()
