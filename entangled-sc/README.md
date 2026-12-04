# EntangledSBM for Pancreatic β-Cell Differentiation 🧫

This part of the code is for running the pancreatic β-cell differentiation experiment. EntangledSBM **reconstructs differentiation trajectories** from the initial and terminal cell populations across eight single-cell snapshots.

## Environment Installation

From the repository root, create and activate a Python 3.10 environment.

```bash
cd entangled-sc
conda create -n entangled-sc python=3.10 pip -y
conda activate entangled-sc
python -m pip install -r requirements.txt
```

## Data

The Veres dataset contains 51,274 cells across eight snapshots. The `samples` column labels snapshots `0` through `7`, and `x1` through `x30` contain the principal-component coordinates. [Veres et al. (2019)](https://doi.org/10.1038/s41586-019-1168-5), [GEO accession GSE114412](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE114412)

The bridge learns from the initial and terminal distributions. The RBF manifold potential uses pooled coordinates from all eight snapshots without time labels. The intermediate snapshots supply the reference distributions for evaluation.

The bundled CSV matches the file distributed by DeepRUOTv2. [Upstream CSV](https://github.com/zhenyiizhang/DeepRUOTv2/blob/main/data/Veres_alltime.csv), [upstream license](data/LICENSE)

```text
entangled-sc/data/
└── Veres_alltime.csv  # Snapshot labels and 30 principal components
```

## Running Experiments

The launcher in `entangled-sc/scripts/` supports cross-entropy (`ce`) and log-variance (`lv`). Both use [the Veres configuration](configs/veres.yaml).

**Before running experiments**

1. Activate the environment with `conda activate entangled-sc`.
2. Set `CUDA_VISIBLE_DEVICES` if you need to select a GPU. The launcher defaults to CUDA.
3. To enable Weights & Biases logging, run `wandb login` and append `--wandb` to the command.

**To run either objective in the background with `nohup`, use these commands from the repository root.**

```bash
cd entangled-sc/scripts
nohup bash veres.sh ce > veres-ce.log 2>&1 &
nohup bash veres.sh lv > veres-lv.log 2>&1 &
```

Each run uses 100 rollouts, 1,000 optimizer updates per rollout, and 100 simulation steps. Append `--seed <integer>` to change the default seed of 2.

Evaluation runs automatically after training and reports Wasserstein-1 in 30-PC space at each snapshot from `t=1` through `t=7`. [Paper results](../README.md#pancreatic-β-cell-differentiation), [published CytoBridge and DeepRUOT baseline scores](https://arxiv.org/abs/2505.11197)

## Overview of Outputs

**Training and evaluation outputs are saved to a separate directory for each run.**

```text
entangled-sc/results/<run>/
├── positions/        # Trajectories generated during training
├── test_paths.npy    # Evaluation trajectories
└── wasserstein.json  # Wasserstein-1 by snapshot
```

**PyTorch Lightning saves model checkpoints under the run directory with the default logger settings.**

```text
entangled-sc/results/<run>/
└── checkpoints/
    └── epoch=N-step=M.ckpt
```

**The `nohup` commands above write the training logs to these files.**

```text
entangled-sc/scripts/
├── veres-ce.log
└── veres-lv.log
```
