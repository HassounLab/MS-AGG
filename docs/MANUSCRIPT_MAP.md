# Manuscript-to-code map

The entries below use the table labels from the manuscript source.

- `tab:retrieval`: five candidate settings; four MS-AGG rankers. Retained MassSpecGym nonlinear training is `reproduction/training/massspecgym/train.py`. Linear pairwise training and pointwise baseline evaluation are in `training/linear_pairwise/` and `evaluation/evaluate_linear_fixed.py`.
- `tab:ablation`: pointwise logistic regression and fixed aggregation baselines. `evaluation/evaluate_linear_fixed.py SETTING fixed` for rank product, RRF and Borda. Global/within-pool z-mean are also available in the general package; matching historical ties requires the retained analysis conventions.
- `tab:matched-features`: annotation scores (3), derived features (16), all 19 on MassSpecGym formula pools. `training/linear_pairwise/feature_subsets.py` replays the four-seed linear pairwise control; `training/massspecgym/train.py --feature-subset annotation` or `--feature-subset derived` runs the nonlinear controls. Full-feature LambdaMART uses `train.py`.
- `tab:tool-ablation`: derived features plus individual/combined annotation scores. Pass `--feature-subset` with `derived`, `flare`, `iceberg`, `jestr`, `flare_iceberg`, `flare_jestr`, or `iceberg_jestr` to `training/massspecgym/train.py`. All-three/all-feature predictions come from `train.py`.
- Supplement, paired Spectraverse comparisons: `reproduction/statistics/spectraverse.py`. Cross-dataset transfer: `reproduction/training/transfer.py`. Both commands are in the reproduction guide.
- MCES: `reproduction/evaluation/score_mces.py` exposes the two benchmark-specific conventions. Retained cache processing is in `evaluation/compute_mces.py`.

The four-seed feature-subset results are in `results/reference/pairwise_feature_subsets.json`.

## Upstream feature generation

The release accepts candidate-aligned cached features. The benchmark training split supplies reference libraries; the original benchmark validation split supplies ranker fitting and selection queries. No raw-spectrum tool is retrained by the general `msagg` CLI. External model checkpoints, feature construction provenance, and large candidate arrays need a separate versioned artifact publication before a third party can reproduce every table from this repository alone.
