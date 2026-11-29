# Train and evaluate rankers

First freeze fitting, selection, and final-test query sets. Do not tune a configuration using final-test performance. The multi-seed command checks that final-test query IDs and reference molecules are disjoint from both fitting and selection sets. This check covers the supplied ranker data; it cannot audit third-party pretraining corpora.

Run a preselected configuration on four seeds:

```bash
python -m msagg.experiment \
  --train data/fitting.npz --validation data/selection.npz \
  --test data/test.npz --config configs/reference_yetirank.json \
  --seeds 0 1 42 2024 --output runs/yetirank_four_seeds
```

Each seed saves a native model, scores, and complete per-query metrics. `summary.json` reports the mean and sample standard deviation (`ddof=1`) of individual-model metrics. All metrics use percentage units, including MRR. This does not form an ensemble. The evaluation tie seed is fixed across fits by default; use `--tie-seed` to declare a different tie rule seed.

Early stopping uses only the supplied selection set and the configured group cap. Fixed-budget fits do not use selection labels for optimization. Training and selection caps never truncate final-test pools.

## Matched feature controls

For manuscript results, follow [the reproduction guide](../reproduction/README.md). For a new portable experiment:

Copy the chosen configuration and add a `features` list containing the exact desired names. For a MassSpecGym external-scores-only control:

```json
"features": ["s_flare", "s_iceberg", "s_jestr"]
```

This line is a field to add to an existing JSON object. Spectraverse uses the eligible external features documented in the data schema. Keep query/candidate pools, seeds, training budget, and selection procedure fixed between the full and reduced representations.

For fixed fusion of a subset, save a named-column subset first:

```python
from msagg.data import Candidates
data = Candidates.load('data/test.npz')
data.select_features(['s_flare', 's_iceberg', 's_jestr']).save('data/test_external.npz')
```

Then use `msagg fuse` and `msagg evaluate` on that file. All feature columns passed to fixed fusion must be oriented so that larger means better. A distance requires an explicitly documented sign conversion before fusion. No method infers a column's meaning from its name.

## Selecting among the four MS-AGG rankers

Train each declared family on the same fitting queries with the same selection file passed as `--validation`. Supply a JSON mapping family names to their fitted model directories, then run:

```bash
python -m msagg.selection --data data/selection.npz --candidates configs/candidates.json --output runs/selection.json
```

For each family, the command averages candidate scores across runs on the same validation queries, then ranks each pool and computes 2D Hit@1. It selects the family with the highest ensemble Hit@1. Ties use mean per-run Hit@1, followed by the fixed family order (LambdaMART, YetiRank, MLP, linear pairwise). Every model must record the checksum of the supplied validation file. Use the four fitted seeds for each manuscript ranker. Evaluate pointwise logistic regression separately as a baseline. This selects the family, not a checkpoint. Keep within-model checkpoint rules declared separately. The `candidates.json` file is experiment-specific; it must contain actual model directories from your runs.
