# From spectra to candidate features

The feature pipeline has three stages:

1. Encode each query spectrum with DreaMS and predict four molecular fingerprints.
2. Retrieve reference neighborhoods and compute 16 candidate-level derived features.
3. Append aligned FLARE, JESTR and, for MassSpecGym, ICEBERG scores.

The resulting matrices can be used with the training and evaluation commands in the repository. Candidate pools are inputs to this pipeline.

## Environment and inputs

Use the conda environment from the [installation guide](../README.md#installation). Install [DreaMS](https://github.com/pluskal-lab/DreaMS) and download its [pretrained encoder](https://zenodo.org/records/10997887). The example below uses the MS-AGG mapper weights and a reference library for the chosen benchmark and fold.

The real-data checks use Linux/Python 3.10, PyTorch 2.6.0 with CUDA 12.4, NumPy 2.2.6 and RDKit 2025.3.6. Use CUDA for manuscript feature replay: CPU top-k tie choices and transformer execution can differ from the retained GPU runs.

The MGF needs a unique `NAME`, `IDENTIFIER` or `TITLE`, precursor m/z (`PRECURSOR_MZ` or `PEPMASS`), and peaks. `--fold` selects records by their `FOLD` metadata. For formula-based settings, the query formula can be supplied in the MGF or a TSV with `identifier` and `formula` columns. Mass-based pools require a MIST-CF prediction TSV through `--formulas`.

## Encode query spectra

```bash
python -m msagg.features.encode \
  --mgf spectra.mgf --fold test --setting formula \
  --dreams-checkpoint data/artifacts/upstream/dreams/ssl_model.ckpt \
  --checkpoint-root data/artifacts/checkpoints/fingerprints \
  --device cuda --batch-size 128 --output runs/encoded
```

Use `mass`, `formula`, `decoy`, `sv_pubchem`, or `sv_decoy` as the setting. For `mass`, add `--formulas data/artifacts/formulas/massspecgym/test.tsv`.

Preprocessing keeps the 60 most intense peaks and preserves the metadata scaling used to train each benchmark's mappers. Outputs contain query IDs, embeddings, predicted fingerprints, and metadata. Reference SMILES are not read by the encoder.

## Supply candidates and annotation scores

Use one JSON object per line, in spectrum order:

```json
{"query_id":"query-1","canons":["CCO","COC"],"annotation_scores":{"s_flare":[0.8,0.2],"s_jestr":[0.5,0.3],"s_iceberg":[-0.1,-0.7]}}
```

Scores must be finite and follow the candidate order. Spectraverse uses FLARE and JESTR. An optional `reference_smiles` field supplies evaluation labels; feature construction does not use it for scoring.

For manuscript replay, export the frozen candidate pools and annotation scores:

```bash
python -m reproduction.data.export_candidates \
  --root data/artifacts --mgf spectra.mgf --setting formula --fold test \
  --output runs/candidates.jsonl
```

For fresh annotation scores, export each tool's predictions as JSONL records with `query_id`, `canons`, and `scores`, then align them by identity:

```bash
python -m msagg.features.attach_scores \
  --candidates runs/pools.jsonl \
  --scores s_flare=runs/flare.jsonl \
  --scores s_jestr=runs/jestr.jsonl \
  --scores s_iceberg=runs/iceberg.jsonl \
  --output runs/candidates.jsonl
```

The alignment command rejects missing queries/candidates and conflicting scores. FLARE, JESTR and ICEBERG run in their upstream environments; their retained checkpoints are included in `upstream-checkpoints`. The manuscript export above reuses saved scores and does not rerun those models. Runnable inference adapters and their environments are documented in [Annotation scores](ANNOTATION_SCORES.md).

## Construct features

```bash
python -m msagg.features.build \
  --encoded runs/encoded \
  --library data/artifacts/libraries/massspecgym/test \
  --candidates runs/candidates.jsonl \
  --device cuda --output runs/features
```

Each output shard follows the [candidate matrix format](DATA_FORMAT.md), with 19 columns for MassSpecGym or 18 for Spectraverse. `--internal-only` builds the 16 derived features without annotation scores. The manifest records feature names.

The reference library is fixed for each benchmark setting and fold. For novel spectra, a reference library must be constructed from the intended reference data before scoring. `reproduction.data.export_reference_library` converts the retained benchmark libraries into portable NumPy arrays and a checked manifest.
