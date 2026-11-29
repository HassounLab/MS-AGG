# MS-AGG

MS-AGG learns to combine molecular annotation scores and spectrum–structure features to rank candidate molecules from MS/MS spectra.

<p align="center">
  <img src="docs/assets/method-overview.png" alt="MS-AGG method overview" width="800">
</p>

## Installation

Create a conda environment and install MS-AGG.

```bash
git clone https://github.com/HassounLab/MS-AGG.git
cd MS-AGG
conda create -n msagg --override-channels -c conda-forge python=3.11 pip -y
conda activate msagg
python -m pip install -e '.[features,linear,trees,neural]'
```

On macOS, install the OpenMP runtime for LightGBM with `conda install --override-channels -c conda-forge llvm-openmp`.

## Quick start

Run a linear pairwise ranker on a small synthetic dataset:

```bash
python examples/make_toy_data.py
msagg split --data data/toy.npz --unit molecule --fraction 0.2 --seed 7 --output runs/toy_split
msagg train --data runs/toy_split/train.npz --config configs/reference_pairwise.json --output runs/toy_pairwise
msagg predict --data runs/toy_split/validation.npz --model runs/toy_pairwise --output runs/toy_scores.npz
msagg evaluate --data runs/toy_split/validation.npz --scores runs/toy_scores.npz --output runs/toy_metrics.json
```

For your own data, see the [input format](docs/DATA_FORMAT.md) and [model configurations](configs/).

## Reproduce the paper

See the [checkpoint guide](docs/ARTIFACTS.md) and [reproduction guide](reproduction/README.md). The [spectrum-to-feature workflow](docs/RAW_SPECTRA.md) describes encoding, neighborhood features, and annotation-score inputs.

## License

[MIT](LICENSE).
