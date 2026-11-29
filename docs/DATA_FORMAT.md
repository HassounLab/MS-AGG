# Candidate matrix schema

NPZ archives are read with `allow_pickle=False`. Required fields:

| Field | Shape | Meaning |
|---|---|---|
| `X` | `(N, F)` | Floating candidate features; NaN means missing, infinity is rejected |
| `offsets` | `(Q+1,)` | Integer query boundaries, beginning at 0 and ending at N; groups cannot be empty |
| `query_ids` | `(Q,)` | Unique nonempty strings |
| `candidate_keys` | `(N,)` | Nonempty structure identity keys aligned to matrix rows |
| `reference_keys` | `(Q,)` | Reference identity, or empty for unlabeled inference |
| `feature_names` | `(F,)` | Unique names in matrix column order |

Use the first InChIKey block consistently for 2D-connectivity evaluation. The evaluator compares supplied keys; it cannot infer whether arbitrary keys use a different identity convention. Empty references are allowed for prediction but rejected for fitting, splitting by molecule, and evaluation. A known reference that is absent from the pool receives zero retrieval credit in the all-query metrics and is excluded from the conditional metrics.

Queries with duplicate candidate identities retain all candidate rows. Multiple matching rows are positive during training, and retrieval uses the first matching rank. Pool deduplication is a separate preprocessing decision and must be documented; the exporter does not silently deduplicate.

## Feature names

The manuscript's 16 internal features are:

```text
s_r3 s_r2 s_av s_ap pn_msn pn_msn_spec
s_anchor_max s_anchor_posw
nn_max_K10 nn_max_K30 nn_max_K100 nn_mean_K100
joint_spec_max joint_mol_max joint_mol_wmean joint_mol_top3
```

MassSpecGym additionally uses `s_flare`, `s_iceberg`, and `s_jestr`; Spectraverse uses `s_flare` and `s_jestr`. Save the feature names alongside the matrix. Models select and reorder by name at prediction time.

Fixed fusion treats every supplied column as higher-is-better. Z-score fusion standardizes finite values separately within each query and column, then averages the available standardized values for each candidate. An entirely missing candidate receives zero. RRF and Borda rank only the finite entries in a column and assign no contribution to missing entries. Entirely missing columns are omitted. Declare the selected feature columns and missing-value convention when comparing fusion results.

## Convert a feature pickle

For a pickle containing a dictionary of query records with `canons`, `gt_canon`, and aligned arrays for each feature:

```bash
python scripts/convert_feature_pickle.py \
  --input /path/to/aligned_features.pkl \
  --features /path/to/feature_names.json \
  --output data/features.npz --trusted-pickle
```

`feature_names.json` is a JSON list of names in the intended model order. RDKit converts SMILES to 2D keys, failing on invalid molecules. Pickles execute code when loaded; only convert trusted local artifacts. Public exchange should use the resulting pickle-free format.

This exporter does not combine independent component-score files. Join such files by explicit query and candidate identifiers and verify their alignment before conversion. Input and output require sufficient RAM for the full matrix; the initial exporter is not a streaming conversion tool.
