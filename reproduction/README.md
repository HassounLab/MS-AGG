# Manuscript reproduction

Run the commands below from the repository root after installation.

- `data/`: feature export and saved split preparation.
- `training/`: manuscript model fits, feature subsets, and validation selection.
- `evaluation/`: predictions, fixed aggregation rules, and MCES.
- `statistics/`: paired comparisons and uncertainty estimates.
- `artifacts/`: artifact verification and packaging.

Shared artifact utilities live in `common.py`.

See [data and checkpoints](../docs/ARTIFACTS.md) and [raw spectra](../docs/RAW_SPECTRA.md) for the feature pipeline.

## Data and split

Set `MSAGG_DATA_ROOT` to the local artifact tree. The reproduction commands use the directories below. To install an older multipart bundle in this layout, run `python -m reproduction.artifacts.install_bundle` with its original manifest.

- `features/massspecgym/formula/{val,test}.npz`
- `features/massspecgym/mass/`
- `features/massspecgym/decoy/`
- `features/spectraverse/{pubchem,decoy}/`
- `selection/inputs/SETTING/` (saved split indices)
- `massspecgym/inputs/SETTING_{val,test}.npz` (aligned updated ICEBERG scores)
- `massspecgym/SETTING/ALGORITHM/seed_42/split.npz` (retained query IDs)

The original benchmark train/test split is unchanged. The fitting/selection split uses 90/10 of benchmark validation queries. Reuse the saved IDs instead of generating a different split. Mass-based formula-dependent features use MIST-CF predictions, not the reference formula. Updated ICEBERG scores use observed collision energy when present and 30 eV when missing; sodium adducts are evaluated normally.

## Linear models and fixed rules, all five settings

From the repository root:

```bash
export MSAGG_DATA_ROOT=/path/to/artifact-tree
python -m reproduction.evaluation.predict_pairwise formula 0 --output runs/formula_pair_0.npz
python -m reproduction.evaluation.evaluate_linear_fixed formula point --output runs/formula_point
python -m reproduction.evaluation.evaluate_linear_fixed formula fixed --output runs/formula_fixed
```

Repeat pairwise replay for seeds `0 1 42 2024`. Setting names are `mass`, `formula`, `decoy`, `sv_pubchem`, and `sv_decoy`. `point` uses the retained 90% fitting queries, balanced logistic regression, C=1, and L-BFGS. `fixed` computes rank product, RRF (k=60), and Borda using all 19 MassSpecGym or 18 Spectraverse features. Retained matching is 2D connectivity for reported retrieval metrics; canonical labels used during original fitting are preserved.

These scripts keep the original population, pair sampling, scaling, and tie conventions. The general package's `Candidates` training labels use supplied identity keys; it is not a byte-for-byte replacement for these replay scripts. Each historical script requires its listed data artifacts; this source archive alone does not contain them.

## Nonlinear MassSpecGym runs and feature controls

```bash
export MSAGG_OUTPUT_ROOT=/path/to/new-model-runs
python -m reproduction.training.massspecgym.train formula lambdamart 0
python -m reproduction.training.massspecgym.train formula lambdamart 0 --feature-subset annotation
python -m reproduction.training.massspecgym.train formula lambdamart 0 --feature-subset derived
```

Repeat for the four seeds. `train.py` supports mass, formula, decoy and the three nonlinear models. These scripts retain original checkpoint selection on held-out NDCG@10. The subsequent comparison **between the four MS-AGG rankers** uses held-out Hit@1.

Spectraverse nonlinear training remains in `training/selection/run_selection_verification.py` with its recorded protocol and prepared inputs; the current archive does not yet provide a single-command reconstruction of every Spectraverse result and supplemental artifact.

## Linear pairwise feature subsets

Run `python -m reproduction.training.linear_pairwise.feature_subsets annotation 0` with the two root environment variables above. Repeat with `derived` and `all`, and seeds `0 1 42 2024`. Each run saves the model, split, predictions and metrics to a new directory.

`results/reference/pairwise_feature_subsets.json` records all four seeds for annotation scores (3), derived features (16), and all 19 features. The grouped data and fixed seeds remain identical across subsets; only the selected feature columns change.

## Metrics and MCES

Use `python -m reproduction.evaluation.score_mces --help` for the portable MCES evaluator; its required schema is documented in that command. MassSpecGym retains distances/bounds above 15 without a per-pair time limit. Spectraverse uses a 30-second limit and clips/falls back to 15 with explicit error accounting. Never combine different conventions into one metric population.

`evaluation/compute_mces.py` preserves the corresponding retained-cache evaluation, where available.

## Spectraverse paired comparisons

Run the paired Hit@1 analysis on the released query outcomes, using the four-seed mean for the selected MLP. The bootstrap and sign-flip test group spectra by molecule. Run once for each candidate pool:

```bash
python -m reproduction.statistics.spectraverse --vectors results/reference/spectraverse/pubchem.npz --output pubchem_statistics.json
python -m reproduction.statistics.spectraverse --vectors results/reference/spectraverse/decoy.npz --output decoy_statistics.json
```

## Cross-dataset transfer

Use the frozen MassSpecGym formula matrices and the final Spectraverse PubChem shards with complete FLARE and JESTR scores. Each input contains original query IDs, candidate features, offsets, and canonical-SMILES match labels. This experiment trains on benchmark validation queries, with all 18 shared features, and evaluates the full test pools.

```bash
python -m reproduction.training.transfer \
  --msgym-val "$MSAGG_DATA_ROOT/features/massspecgym/formula/val.npz" \
  --msgym-test "$MSAGG_DATA_ROOT/features/massspecgym/formula/test.npz" \
  --sv-val "$MSAGG_DATA_ROOT/features/spectraverse/pubchem/val" \
  --sv-test "$MSAGG_DATA_ROOT/features/spectraverse/pubchem/test" \
  --output transfer.json
```

The output groups results by test dataset, then training condition. Each model uses 200 boosting rounds. Fine-tuning adds 100 rounds on MassSpecGym. The joint model concatenates Spectraverse training groups followed by MassSpecGym groups.
