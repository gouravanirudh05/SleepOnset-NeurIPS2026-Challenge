# Sleep_Onset — Track 03 (Sleep Onset), Neural Interfaces 2026

Predict the seconds remaining until the first N2 sleep epoch (capped at 600 s)
from a short EEG window.

| Phase | Data | Input | Metric (lower is better) |
|---|---|---|---|
| Warm-up | Sleep-EDF Expanded, 16-subject test split (random state 33) | 2 ch × 600 samples, 120 Hz (5 s) | binned MAE over `[0, 40, 90, 300, 600]` s, plus MAE |
| Sealed | private Muse home-EEG cohort | 4 ch, 128 Hz | severity-weighted bMAE (10×/5×/3×/1×), macro-averaged over seen and unseen subjects |

Reference results on Sleep-EDF: chance 205.4 s, EEGNet 143.3 s, REVE frozen
probe 134.9 s bMAE.

This repo is a standalone copy of `tracks/sleep_onset` from the
[official competition repo](https://github.com/neural-interfaces26/2026-competition)
(local copy in `../2026-competition-main-Reference`). The repo root **is** the
Benchopt benchmark, so every `benchopt` command takes `.` as the benchmark path.

**The warm-up has since switched to the Muse data (4 ch, 128 Hz, streamed).**
See [`summary.md`](summary.md) for the current status and all approaches
tried, [`OVERVIEW.md`](OVERVIEW.md) for the full write-up, and
[`SUBMISSIONS.md`](SUBMISSIONS.md) for the sealed-phase upload plan (ZIPs are
attached to the `sealed-submissions` GitHub release; `submissions/` is
git-ignored).

## Layout

```text
objective.py              metric + contract (Sleep-onset objective)
datasets/                 Sleep-EDF (real, ~7 GB) and Simulated
solvers/                  Median, Mean-Ridge, Torch-Linear, EEGNet, REVE
submission_templates/     NeuralBench EEGNet checkpoint -> submission.py wrapper
benchmark_utils/          shared contract (CompetSolver, loaders, metrics)
starter.yml / training.yml  smoke-test and real-data training configs
tools/debug_submission.py   synthetic train -> export -> reload -> ZIP check
tools/staged_hf_models.txt  pretrained HF models cached on the workers
reference/                track description, submission guide, sample submission
requirements-worker.txt   packages available on the Codabench worker
```

## Setup

```bash
bash setup_env.sh          # add --gpu on a CUDA machine
source ~/miniconda3/etc/profile.d/conda.sh && conda activate neural-interfaces26
export BENCHOPT_DATA_HOME=~/Desktop/NeurIPS/data   # where Sleep-EDF is prepared
```

## Contract (what Codabench calls)

`submission.py` must define `class Solver(CompetSolver)` with
`load_model(meta) -> model`, and `model.predict(X)` with `X` of shape
`(B, C, T)` → `(B,)` float latencies in **seconds**. Read weights from
`meta["submission_dir"]`. Use only packages in `requirements-worker.txt`.
Don't hard-code the channel count or sample rate: the sealed phase changes
them to 4 channels at 128 Hz, so read `meta["n_chans"]`, `meta["sfreq"]` and
`meta["n_times"]`. ZIP the files flat: `zip -j sub.zip submission.py weights.pt`.

## Everyday commands

```bash
# Smoke test (no download)
benchopt run . --config starter.yml

# Train a baseline on Sleep-EDF -> outputs/<Solver>/ is a ready submission
benchopt run . --config training.yml                 # Torch-Linear
benchopt run . --config training.yml -s EEGNet -s REVE

# Synthetic pipeline with the warm-up tensor shape
python tools/debug_submission.py --track sleep_onset --skip-install [--model reve]

# Replay a packaged submission folder against Sleep-EDF
COMPET_SUBMISSION_DIR="$PWD/my_submission" \
  benchopt run . -d Sleep-EDF -s "$PWD/my_submission/submission.py"
```

Alternative: the NeuralBench start kit (`neuralbench eeg sleep_onset -m eegnet`)
trains the reference EEGNet; package it with
`submission_templates/neuralbench_eegnet_submission.py` as `submission.py` plus
the checkpoint as `weights.pt`.

## Own model

Copy `solvers/eegnet_reg.py` (or `reve_probe.py`) to `solvers/my_model.py`,
set a unique `name`, then implement `load_model`, `fit` and `save_model`.
Run it with `benchopt run . --config training.yml -s MyModel`.
