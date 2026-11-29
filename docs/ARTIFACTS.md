# Model checkpoints

The fingerprint mapper archive includes three weights each for MassSpecGym and Spectraverse. Together they predict Morgan radius 3, Morgan radius 2, Avalon, and Atom-Pair fingerprints. The code-and-weights ZIP places them in `data/artifacts/checkpoints/fingerprints/`.

For the spectrum encoder, download the pretrained DreaMS weights from the [official release](https://zenodo.org/records/10997887). Pass the checkpoint path to `msagg.features.encode --dreams-checkpoint`. See the [feature workflow](RAW_SPECTRA.md) for the remaining inputs.

## Ranker checkpoints

Linear model files contain coefficients and normalization. Nonlinear model folders retain their model file, normalization, selection metadata and predictions where available. To use a retained checkpoint with `msagg predict`, convert its metadata and normalization without retraining:

```bash
python -m reproduction.artifacts.import_checkpoint \
  --source data/artifacts/checkpoints/pairwise/formula/seed_0/model.npz \
  --algorithm pairwise --features configs/features/massspecgym.json \
  --output runs/formula_pairwise_model
msagg predict --data runs/features/features-00000.npz \
  --model runs/formula_pairwise_model --output runs/scores.npz
```

Pass the model directory for MLP/tree checkpoints, or the individual NPZ file for linear checkpoints. Feature lists must match the checkpoint training columns; subset models require their subset list.
