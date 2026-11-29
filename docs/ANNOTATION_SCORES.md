# Annotation scores from raw spectra

The adapters take an MGF file and JSONL candidate pools. They emit `query_id`, `canons`, and `scores` for `msagg.features.attach_scores`. Run each tool in its own upstream environment; the core MS-AGG environment does not install these tools.

Start with pools without saved annotation scores:

```bash
python -m reproduction.data.export_candidates \
  --root data/artifacts --mgf spectra.mgf --setting formula --fold test \
  --pools-only --output runs/pools.jsonl
export ARTIFACTS="$PWD/data/artifacts"
```

The examples below use MassSpecGym formula pools. Use a new `--work` and output path for each run. Reference SMILES in the candidate file are evaluation labels, not model inputs.

## JESTR

Install the dependencies of [JESTR](https://github.com/HassounLab/JESTR1) in an environment containing MS-AGG. The CPU environment used PyTorch 2.6.0, DGL 1.1.3 and dgllife 0.3.2.

```bash
python -m reproduction.annotations.jestr \
  --source "$ARTIFACTS/upstream/jestr-source" \
  --checkpoint "$ARTIFACTS/upstream/jestr/massspecgym" \
  --params "$ARTIFACTS/upstream/jestr/msgym_params.yaml" \
  --benchmark massspecgym --mgf spectra.mgf --fold test \
  --candidates runs/pools.jsonl --device cpu --output runs/jestr.jsonl
```

For Spectraverse, use `--benchmark spectraverse` and `--checkpoint "$ARTIFACTS/upstream/jestr/spectraverse.ckpt"`. The adapter applies the corresponding spectrum scaling and checkpoint architecture. Invalid Spectraverse molecular graphs raise an error rather than silently assigning scores.

## FLARE

Use a separate Python 3.10 environment for FLARE. Its preprocessing calls the subformula assignment script from [MIST](https://github.com/samgoldman97/mist). The CPU environment used PyTorch 2.6.0, Lightning 2.5.5, torchmetrics 1.4.3, DGL 1.1.3, dgllife 0.3.2, NumPy 1.24.4 and SciPy 1.10.1. Legacy matchms/sparsestack requires this older NumPy/SciPy combination. A GPU run requires a CUDA-enabled DGL build matching its environment.

```bash
python -m reproduction.annotations.flare \
  --source "$ARTIFACTS/upstream/flare-source" \
  --mist-source /path/to/mist \
  --checkpoint "$ARTIFACTS/upstream/flare/flare.ckpt" \
  --params "$ARTIFACTS/upstream/flare/hparams.yaml" \
  --mgf spectra.mgf --fold test --setting formula \
  --candidates runs/pools.jsonl --accelerator cpu \
  --work runs/flare-work --output runs/flare.jsonl
```

The adapter constructs query-specific pools, assigns subformulae, and invokes the retained FLARE model. For `--setting mass`, supply `--formulas` with MIST-CF predictions. The adapter derives the precursor formula from that predicted neutral formula and the observed adduct. It preserves the retained missing-score rule: below the finite candidate minimum when partly missing, zero when the whole query is missing.

## ICEBERG

Use the [official ms-pred implementation](https://github.com/coleygroup/ms-pred) at `bccbed684887baa253c77576710832a499f4adec` with its dependencies. Install this MS-AGG checkout in the same environment.

```bash
python -m reproduction.annotations.iceberg \
  --source /path/to/ms-pred \
  --gen-checkpoint "$ARTIFACTS/upstream/iceberg/gen.ckpt" \
  --inten-checkpoint "$ARTIFACTS/upstream/iceberg/inten_contr.ckpt" \
  --mgf spectra.mgf --fold test \
  --energies "$ARTIFACTS/spectra/energies/test.tsv" \
  --candidates runs/pools.jsonl \
  --work runs/iceberg-work --output runs/iceberg.jsonl
```

The energy TSV contains `identifier` and `collision_energies`, a JSON list of observed eV values. An empty list uses 30 eV. Both protonated and sodium-adduct queries are processed. Generated spectra use each candidate's structure; no query reference structure or reference formula is passed to ICEBERG. Candidate rejection follows the official strict sanitization and distance-one rule.

## Align and build

Continue with [score alignment and feature construction](RAW_SPECTRA.md#supply-candidates-and-annotation-scores). Spectraverse has no ICEBERG column.

Fresh upstream inference is not guaranteed to reproduce archived floating-point scores or tied rankings exactly. For the manuscript tables, use the archived annotation-score export.
