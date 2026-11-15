# Sleep Onset (Track 03): competition, data, setup and methods

This document covers the whole project in one place:

- what the competition asks;
- where the data comes from and what it looks like;
- how this repo and this machine are set up;
- every modelling approach tried, with results.

For the condensed status and the submission catalogue, see
[summary.md](summary.md). For the paper-by-paper reasoning, see
[experiments/RESEARCH.md](experiments/RESEARCH.md).

All scores are errors in seconds, so **lower is better** everywhere.

---

## Contents

1. [The competition](#1-the-competition)
2. [The data](#2-the-data)
3. [From recordings to model inputs](#3-from-recordings-to-model-inputs)
4. [Repository layout](#4-repository-layout)
5. [Local setup on this machine](#5-local-setup-on-this-machine)
6. [Methods, era 1: Sleep-EDF](#6-methods-era-1-sleep-edf-warm-up-v1-now-obsolete)
7. [Methods, era 2: Muse](#7-methods-era-2-muse-current)
8. [Results at a glance](#8-results-at-a-glance)
9. [Risks, open questions and next steps](#9-risks-open-questions-and-next-steps)
10. [Glossary](#10-glossary)

---

## 1. The competition

### 1.1 What it is

The competition is **Neural Interfaces 2026**. The dataset deposit calls it
the "EEG/EMG Foundation Challenge 2026". It has four tracks, and this repo
is **Track 03: Sleep Onset**.

- **Sponsor and scientific lead:** Muse (Interaxon), the maker of the
  consumer EEG headband.
- **Organisers:** Yneuro, Inria and UC San Diego (SCCN).
- **Website:** <https://neural-interfaces26.github.io/tracks.html#track-3>
- **Codabench (submission platform):**
  <https://www.codabench.org/competitions/17983/>
- **Official code:** <https://github.com/neural-interfaces26/2026-competition>.
  Cloned here as `../2026-competition-latest`.

### 1.2 The task

> Given a short window of a continuous **4-channel, 128 Hz** home EEG
> recording, predict the number of **seconds remaining until the first N2
> sleep epoch**, capped at **600 s**.

**What N2 is.** Sleep is scored in 30-second *epochs*, using the AASM
stages W (wake), N1, N2, N3 and REM:

- **N1** is the light, transitional "drifting off" stage.
- **N2** is the first stage of established sleep. It is marked by sleep
  spindles and K-complexes.

"Sleep onset" here means the first epoch scored N2.

**Why it matters.** A device that knows how close you are to falling
asleep can time interventions: stop audio, dim lights, or start a
sleep-promotion protocol.

### 1.3 The metric: W-bMAE

The true time-to-onset of every window falls into one of four bins:

| Bin | True time to N2 | Severity weight |
|---|---|---|
| 0 | [0, 40) s | **10** |
| 1 | [40, 90) s | **5** |
| 2 | [90, 300) s | **3** |
| 3 | [300, 600] s | **1** |

The score for **one recording** is computed in two steps:

1. Compute the MAE inside each non-empty bin.
2. Take the severity-weighted average of those bin MAEs:

```text
W-bMAE(recording) = Σ_b  w_b · MAE_b  /  Σ_b w_b        (sum over non-empty bins only)
```

The **warm-up score** is the mean of this over recordings.

The **sealed score** is computed separately for:

- **seen** participants: new nights of people who are in the training data;
- **unseen** participants: people who are not in the training data.

The final ranking metric is the **macro-average of the two**.

**Consequences worth internalising:**

- A recording that reaches N2 has exactly **8 windows** in bin 0, 10 in
  bin 1 and 42 in bin 2. Every other window is in bin 3, usually hundreds
  of them.
- Bin 0's 8 windows carry 10/19 ≈ **53%** of the recording's score. The
  hundreds of bin-3 windows carry 1/19 ≈ 5%.
- The metric therefore rewards being **precise in the last 40 s** far
  more than being right about the long wake period.
- Averaging per recording means a short recording counts as much as a
  long one. Within a short recording, each window counts for more.
- Since a capped prediction of 600 is often right for far windows, MSE
  training is badly mismatched to this metric (see §6.1).

### 1.4 Phases

| Phase | Data | Input | Scoring |
|---|---|---|---|
| Warm-up v1 (until 13 Oct 2026) | Sleep-EDF, 16-subject test split | 2 ch (Fpz-Cz, Pz-Oz), 120 Hz, robust-scaled | **bMAE** (unweighted bins); windows scored independently |
| **Warm-up v2 (current)** | Public Muse data: the 40 test recordings of nm000287 | 4 ch (TP9, AF7, AF8, TP10), 128 Hz, **raw µV** | W-bMAE per recording, averaged; **streamed** |
| **Sealed (final ranking)** | Private Muse cohort | as v2 | W-bMAE, seen/unseen macro-average; streamed |

**The warm-up v2 leaderboard is not the final ranking.**

- Its 40 test recordings come from participants who also appear in
  training, so it measures only the *seen* half of the final metric.
- It has a standard error of about **±2.4**, so gaps under about 1 point
  are invisible on it.
- Only the sealed phase decides the ranking.

### 1.5 The submission contract

Codabench runs your `submission.py` inside the official Benchopt
benchmark:

```python
class Solver(CompetSolver):           # benchmark_utils/base_solver.py
    def load_model(self, meta):       # read weights from meta["submission_dir"]
        ...
        return model                  # model.predict(X) -> (B,) seconds

# X: torch tensor (B, C, T) on meta["device"]; for Muse: C = 4, T = 640 (5 s × 128 Hz)
```

**Streaming rules (warm-up v2 and sealed):**

- Each recording is fed one 5-s window at a time, **in time order**, from
  its start up to its first N2 epoch.
- Before each recording, the platform gives you a **fresh copy** of the
  model and calls `reset_state()`.
- You may keep state across windows of the same recording. That is,
  **past EEG and elapsed time are allowed**; future EEG is not.

**Packaging rules:**

- Use only packages listed in `requirements-worker.txt`. That is mainly
  numpy, torch, scikit-learn, mne and braindecode.
- Read channel names and the sampling rate from `meta` rather than
  hard-coding them.
- The ZIP must be **flat**: `submission.py` plus weight files at the top
  level.

---

## 2. The data

### 2.1 Muse sleep-onset EEG (NEMAR `nm000287`): the current data

| | |
|---|---|
| **Where it lives** | **NEMAR** (NeuroElectroMagnetic data Archive and Resource, UCSD), <https://data.nemar.org/>, dataset **`nm000287` v1.0.0** |
| **DOI** | [10.82901/nemar.nm000287](https://doi.org/10.82901/nemar.nm000287) |
| **How it is fetched** | Automatically, by the official dataset adapter (`datasets/interaxon2026muse.py` → `neuralfetch` → `nemar-py`), which downloads from NEMAR's S3 mirror. There is no manual download or login. Run `benchopt prepare . -d Interaxon2026Muse` (see §5.4). |
| **Size** | about 1.08 GB, 5,613 files |
| **License** | **CC-BY-NC-SA-4.0**: non-commercial, share-alike, credit "Muse Team". Bear this in mind for any use outside the competition. |
| **Content** | **540** at-home recordings from **203** participants, about 157.5 h in total, each **6–30 min** long |
| **Hardware** | Muse S family headband. The exact generation, firmware and reference are unconfirmed. |
| **Channels** | **TP9, AF7, AF8, TP10** (left ear, left forehead, right forehead, right ear), stored at **128 Hz** |
| **Labels** | **One** annotation per recording: the first N2 onset. There is no full hypnogram. |
| **Split** | Train 500 recordings / 203 participants; Test 40 recordings / 40 participants. **Every test participant also appears in training.** |

The original sampling rate is uncertain. The curator assumes the data was
downsampled from 256 Hz, but this is not verified.

#### File layout (EEG-BIDS, BrainVision format)

```text
data/neural_compet/Interaxon2026Muse/download/nm000287/
├── README.md, LICENSE, dataset_description.json
├── participants.tsv / .json        # per participant: recording counts, total duration (no demographics)
├── sessions.json                   # column definitions for the session tables
└── sub-001/
    ├── sub-001_sessions.tsv        # one row per recording: split, duration, n2_onset, QC flags
    └── ses-001/
        ├── sub-001_ses-001_scans.tsv
        └── eeg/
            ├── sub-001_ses-001_task-sleeponset_eeg.vhdr   # BrainVision header (scaling, channels)
            ├── sub-001_ses-001_task-sleeponset_eeg.eeg    # binary signal: multiplexed float32
            ├── sub-001_ses-001_task-sleeponset_eeg.vmrk   # marker file
            ├── sub-001_ses-001_task-sleeponset_eeg.json   # recording sidecar
            ├── sub-001_ses-001_task-sleeponset_events.tsv # the single n2_onset event
            ├── sub-001_ses-001_task-sleeponset_channels.tsv
            └── sub-001_ses-001_space-CapTrak_electrodes.tsv / _coordsystem.json
```

#### What the tables look like

`sub-002/sub-002_sessions.tsv`:

| session_id | split | recording_duration | sample_count | n2_onset | qc_50hz_peak_channels | qc_60hz_peak_channels | qc_large_amplitude_channels |
|---|---|---|---|---|---|---|---|
| ses-001 | test | 630.0 | 80640 | 330.0 | 0 | 4 | 0 |
| ses-002 | train | 870.0 | 111360 | 570.0 | 0 | 4 | 0 |

`…_events.tsv`. The onset is in seconds from the recording start, and
`sample` is zero-based:

| onset | duration | trial_type | value | sample |
|---|---|---|---|---|
| 660.0 | 0.0 | n2_onset | 1 | 84480 |

`…_channels.tsv`. Units are stored as volts, and MNE converts them on
load:

| name | type | units | low_cutoff | high_cutoff | sampling_frequency | status |
|---|---|---|---|---|---|---|
| TP9 | EEG | V | 0.0 | 64.0 | 128.0 | good |
| AF7 | EEG | V | 0.0 | 64.0 | 128.0 | good |
| AF8 | EEG | V | 0.0 | 64.0 | 128.0 | good |
| TP10 | EEG | V | 0.0 | 64.0 | 128.0 | good |

Reading a recording directly (the benchmark does this for you):

```python
from mne_bids import BIDSPath, read_raw_bids
path = BIDSPath(root="…/nm000287", subject="001", session="001", task="sleeponset",
                datatype="eeg", suffix="eeg", extension=".vhdr")
raw = read_raw_bids(path)       # applies header scaling; reading the .eeg raw gives wrong amplitudes
```

#### Key properties, including ones that matter for modelling

**1. Every recording ends exactly 300 s after N2 onset.** The total length
therefore reveals the answer. The evaluation hides the total length,
future EEG and the annotations; models may use only EEG up to the current
window.

**2. Onsets mostly sit on a 30-s grid from the recording start.** This is
the scoring-epoch grid.

- **463 of 540** recordings (86%) are on the grid, confirmed against the
  session tables of the full download.
- This is the basis of the phase and lattice models in §7.5.

**3. Off-grid recordings all have N2 15.2–24.9 min after their start.**
They appear to have been trimmed during curation. A trimmed start shows
no device-start "settling" transient in the first window. This is the
basis of the trim gate in §7.5.

**4. N2 onset times (all 540 recordings):**

- range 60 s to 1,500 s; median 11.5 min; mean 12.5 min;
- 10th to 90th percentile: 5.5 to 21.2 min;
- 213 recordings reach N2 within 10 min, so their earliest windows are
  not capped at 600;
- 38 recordings reach N2 within 5 min.

**5. Participants have 1–5 recordings each** (median 3).

**6. Signal-quality flags (whole dataset, from the README):**

| Flag | Recordings |
|---|---|
| 50 Hz mains peak | 200 |
| 60 Hz mains peak | 294 |
| More than 1% of samples above 500 µV on some channel | 128 |

These flags overlap, which suggests a mix of countries (mains frequency)
and noisy contact. Prior filtering is unknown. There are no NaNs or flat
2-s windows in the public data. The sealed data is said to include
**channel dropout, motion artefacts and impedance changes**.

### 2.2 Sleep-EDF Expanded: the former warm-up data

- **Source:** PhysioNet's Sleep-EDF Expanded (Kemp et al. 2000), fetched
  by NeuralBench (`Kemp2000Analysis`), about 7 GB.
- **Montage:** two bipolar channels, Fpz-Cz and Pz-Oz, resampled to
  120 Hz and robust-scaled.
- **What the task used:** the 20 minutes before the first N2 of each
  night, so 240 windows of 5 s per night.
- **Split:** 46 / 16 / 16 subjects (train / val / test, random state 33).
  The test split was the warm-up v1 leaderboard.
- **Status:** no longer scored. It could still be used for pretraining;
  the rules list other recommended sleep datasets too (HMC, PhysioNet
  2018).

---

## 3. From recordings to model inputs

The official streamed task, `neuralbench eeg/_sleep_onset_stream`,
defines the exact windows and targets.

**Windows.** Each recording is cut into **non-overlapping 5-s windows**
(640 samples at 128 Hz). They run from the **recording start** up to the
first N2 epoch, with no filtering and no rescaling, in µV.

A recording with N2 at `onset` seconds yields `N = onset / 5` windows:
between 12 and 300 here.

**Targets.** The target of window `k` (0-based) is measured from the
**end** of the window:

```text
target_k = min(onset − 5·(k+1), 600)
```

- The last window has target 0.
- The 8 windows before onset fall in bin 0, the next 10 in bin 1, and so on.

**Split.** The supplied 500/40 split is kept. Of the 500 training
recordings, **20% of participants without a test recording are held out
as validation**. This gives **412 train / 88 val / 40 test** recordings.

**This repo's export.** `muse/export_muse.py` runs exactly that pipeline
and stores each split as one continuous signal plus its targets, in
`train.npz`, `val.npz` and `test.npz`:

| Field | Shape | Meaning |
|---|---|---|
| `sig` | (4, S) float32 | All recordings of the split, concatenated |
| `rec_off`, `rec_n` | (R,) | Sample offset and window count of each recording |
| `rec_id`, `rec_subject` | (R,) | Recording and participant IDs |
| `y` | (N,) | Target of every window |

The split also writes `meta.json` (sfreq, ch_names, n_times).
`muse/mlib.py` reads these arrays and rebuilds `k`, `N` and the
**uncapped** remaining time for training.

The model never receives `N` or the uncapped time as input.

---

## 4. Repository layout

```text
sleep_pred/
├── Sleep_Onset/                 ← this repo (its root is the Benchopt benchmark)
│   ├── objective.py             metric + contract (Sleep-EDF-era bMAE version)
│   ├── benchmark_utils/         CompetSolver base class, loaders, metrics, NeuralBench task glue
│   ├── datasets/                Sleep-EDF and Simulated adapters (the Muse adapter is in the official repo)
│   ├── solvers/                 official baselines: Median, Mean-Ridge, Torch-Linear, EEGNet, REVE probe
│   ├── submission_templates/    NeuralBench EEGNet checkpoint → submission.py bridge
│   ├── tools/                   debug_submission.py (synthetic train→export→ZIP check)
│   ├── reference/               copies of the track description, submission guide, sample submission
│   ├── experiments/             Sleep-EDF era: spectral features, CNNs, REVE packaging + templates
│   ├── kaggle/                  GPU scripts run on Kaggle: REVE rounds 2–6, sleep stagers, Muse CNNs
│   ├── muse/                    ★ current pipeline: features, GRU, decoder, streaming templates
│   ├── submissions/             uploaded ZIPs (git-ignored, ~790 MB)
│   ├── summary.md               condensed status + submission catalogue
│   └── OVERVIEW.md              this file
├── 2026-competition-latest/     official competition repo (cloned 2026-10-17, commit a66bc23)
├── .venv-muse/                  Python env for the Muse pipeline (NeuralBench 0.4.0)
└── data/                        all data (outside git)
    ├── neuralbench_config.json
    ├── neural_compet/Interaxon2026Muse/download/nm000287/   the BIDS dataset
    ├── neuralbench/{cache,save,data}/                         NeuralBench caches
    ├── muse_arrays/             (to create) exported arrays + feature caches
    └── muse_runs/               (to create) trained runs, trim_gate.npz
```

**The files that matter for the current approach:**

| File | Role |
|---|---|
| [muse/export_muse.py](muse/export_muse.py) | Official streamed task → `muse_arrays/*.npz` |
| [muse/features.py](muse/features.py) | 210 per-window features. The same code is pasted into `submission.py`. |
| [muse/mlib.py](muse/mlib.py) | Loading, recording structure, the official metric, the **Bayes decoder** |
| [muse/train_gru.py](muse/train_gru.py) | Causal GRU / transformer, class and lattice heads, training loop |
| [muse/cv_gru.py](muse/cv_gru.py) | Participant-grouped 5-fold CV (model selection) |
| [muse/train_final.py](muse/train_final.py) | Train the final groups on all 500 recordings |
| [muse/package_cells.py](muse/package_cells.py) + [muse/submission_cells_template.py](muse/submission_cells_template.py) | Build the final streaming `submission.py` + `muse_ens.pt` |

---

## 5. Local setup on this machine

### 5.1 Environments

| Env | Path | Key versions | Use |
|---|---|---|---|
| `.venv` | `Sleep_Onset/.venv` | Python 3.12.5, torch 2.14.1 (CPU), benchopt 1.10, **neuralbench 0.3.1** | Sleep-EDF-era kit; starter smoke test passes |
| `.venv-muse` | `sleep_pred/.venv-muse` | Python 3.12.5, torch 2.14.1 (CPU), benchopt 1.10, **neuralset/neuralfetch/neuraltrain/neuralbench 0.4.0**, nemar-py 0.3.3, braindecode 1.8.1, moabb 1.7.2 | **Muse pipeline** and official replay; official starter passes |

There is no NVIDIA GPU, so everything runs on CPU.

- The GRU pipeline was designed for CPU: about 3 min of inference for the
  40 test recordings.
- The GPU-only experiments (REVE fine-tuning, raw-signal CNNs) were run on
  Kaggle (see [kaggle/](kaggle/)).

### 5.2 Required environment variables

Set these in every shell that runs the official tooling or the export:

```powershell
$env:BENCHOPT_DATA_HOME = "C:\Users\Subhash\Documents\VScodeProjects\sleep_pred\data"
$env:NEURALBENCH_CONFIG = "C:\Users\Subhash\Documents\VScodeProjects\sleep_pred\data\neuralbench_config.json"
..\.venv-muse\Scripts\Activate.ps1
```

**Why each is needed:**

- **Without `BENCHOPT_DATA_HOME`**, benchopt looks for data inside the
  cloned repo and reports the dataset as not prepared.
- **Without `NEURALBENCH_CONFIG`**, NeuralBench either asks for its cache
  paths interactively or silently uses a temp folder.

### 5.3 Paths the code assumes

The `muse/` scripts resolve these relative to the repo, so the folder
names above must be kept:

- `sleep_pred/2026-competition-latest/tracks/sleep_onset`: the official
  `benchmark_utils`;
- `sleep_pred/data/muse_arrays`: the exported arrays.

Several Sleep-EDF-era scripts in `experiments/` still hard-code
`~/Desktop/NeurIPS/...` or `/home/gourav-anirudh/...` paths. They only
matter if you return to that era.

### 5.4 Setup steps and status

| # | Step | Command / location | Status |
|---|---|---|---|
| 1 | Clone the official repo | `git clone https://github.com/neural-interfaces26/2026-competition sleep_pred/2026-competition-latest` | ✅ done |
| 2 | Muse environment | `.venv-muse` from `2026-competition-latest/requirements.txt` | ✅ done |
| 3 | Download + prepare the Muse data | in `2026-competition-latest/tracks/sleep_onset`: `benchopt prepare . -d Interaxon2026Muse` (log: `data/prepare.log`) | ✅ done: 2.2 GB in `data/neural_compet` (download + window cache) |
| 4 | Export arrays + feature caches | `python muse/export_muse.py --data ../data/neural_compet --out ../data/muse_arrays` | ✅ done: 412 / 88 / 40 recordings; 61,303 / 13,803 / 5,869 windows; `feat_{train,val,test}.npy` (210 features) cached |
| 5 | Verify: replay the shipped ZIP | unzipped at `data/replay/muse_lattice_tv`; in the official track folder: `$env:COMPET_SUBMISSION_DIR="<dir>"; benchopt run . -d Interaxon2026Muse -s <dir>/submission.py` | ✅ **37.8366**, identical to the leaderboard's 37.84 (log: `data/replay/replay_lattice.log`) |
| 7 | Current best: REVE-stacked build (`muse_reve_tv.zip`, from Gourav) | ZIP in `submissions/`, unzipped at `data/replay/muse_reve_tv`; unpacked by `muse/extract_v4.py` into `data/muse_runs/reve_tv/group_*.pt` (9 groups) and `data/kaggle_out/muse_reve/` (`reve_full.pt`, `reve_positions.json`, `reve_test_full.npy`). Repackaging with `package_v4.py --bank …` reproduces the checkpoint exactly. | ✅ replay **37.1667** (= LB 37.17). Missing: `reve_oof_tv.npy` (Kaggle fold models), needed only to *train* new REVE-stacked groups |
| 6 | Pieces for rebuilding the final model | trim gate extracted to `data/muse_runs/trim_gate.npz` (`muse/extract_trim_gate.py`); group recipes in `muse/final_groups_{class,lattice}.json` | ✅ ready; retraining not run (see §7.6) |

**Daily start:**

```powershell
cd C:\Users\Subhash\Documents\VScodeProjects\sleep_pred\Sleep_Onset
. .\tools\muse_env.ps1          # activates .venv-muse and sets BENCHOPT_DATA_HOME / NEURALBENCH_CONFIG
python muse/cv_gru.py --name try1 --cfg '{\"hidden\": 128, \"emb\": 96}' --out ..\data\muse_runs\cv_try1
```

Model selection uses `muse/cv_gru.py` (5-fold, participant-grouped OOF).
`$env:SLEEP_OFFICIAL` points at the official track folder for replays.

---

## 6. Methods, era 1: Sleep-EDF (warm-up v1, now obsolete)

The Sleep-EDF models were built for windows scored independently. They
work on 2 bipolar channels with clamped, scaled input.

On Muse they score about 60 W-bMAE, roughly a constant prediction. The
ideas below still matter, because the **output design (§6.1) carried
over**.

### 6.1 The core recipe: classify, calibrate, decode for the metric

**1. Discretise the latency into classes.** 18 classes, finer near onset
(10-s classes below 40 s, 60-s classes above 300 s).

- Train with cross-entropy, sometimes with SORD soft labels that spread
  mass to neighbouring classes.
- Classification beats MSE regression here. MSE predicts the conditional
  *mean*, which the heavy 600-capped mass drags far from onset.

**2. Calibrate.** Temperature-scale the logits on validation (Guo et al.
2017).

**3. Decode with the Bayes rule for the metric.** For a weighted absolute
error, the optimal point prediction is a **weighted median** of the
posterior. Each class is weighted by its bin's `severity / prior`.

- Decoding for bMAE when the metric is W-bMAE cost **15 points** (77 vs 62).
- So later templates choose the decoding weights from the montage.

**4. Ensemble.** Average the calibrated posteriors over seeds, or average
the weights of same-recipe fine-tunes ("soups").

### 6.2 Models tried (Sleep-EDF test bMAE)

| Model | bMAE | Notes |
|---|---|---|
| Chance | 205.4 | Organiser reference |
| EEGNet (MSE) | 143.3 | Organiser baseline |
| REVE frozen probe (MSE) | 134.9 | Organiser baseline |
| Spectral features + logistic regression | 117.3 | 47 features per channel, pooled across channels |
| AttnSleep / U-Sleep / DeepSleepNet | 119–122 | Published sleep stagers, braindecode implementations, seed ensembles |
| CBraMod, fine-tuned | 116.6 | Criss-cross transformer EEG foundation model |
| REVE-base, full fine-tune (LP 2 + FT 4 epochs, LLRD 0.85), 5-seed soup, train+val | 112.2 | `reve_ft_final.zip` |
| **REVE + LoRA r=16 on attention, fixed 5 epochs, 5-seed soup** | **107.5** | `reve_lora_r3.zip`; best of the era |
| LoRA + multi-task (re-onset episodes + W/N1 stage head) | 107.9 | Better on val, flat on test |
| REVE-large (390M) + LoRA | 106.7 (train-only) | Never retrained on train+val before the switch |

REVE is a 69M-parameter EEG foundation model with 4D positional
encoding, so it accepts any montage.

### 6.3 What was learned

- **Full fine-tuning or LoRA of a foundation model was the only thing
  that clearly beat handcrafted spectral features.** Frozen backbones
  lost.
- **Validation was mostly noise.** With 16 subjects per split, val and
  test correlated at r = 0.20. Fixed schedules plus soups cut the
  seed-to-seed spread from ±3.5 to ±0.6.
- **More subjects help.** Training on train+val beat training on train
  alone for every seed.
- **Neutral or negative:**
  - test-time augmentation;
  - random-offset crops;
  - uncapped targets;
  - tuning decoder weights on val;
  - SORD vs hard labels;
  - slow-eye-movement features;
  - amplitude side input;
  - adding the Sleep-EDF telemetry nights: worse, because hospital
    pre-sleep wake differs from home wake.
- **Augmentations used** (following Rommel et al. 2022): time reverse,
  sign flip, FT surrogate, small frequency shift, channel dropout.
  Gaussian noise and smooth time masks were avoided, because they erase
  spindles.

---

## 7. Methods, era 2: Muse (current)

**Model selection.** Participant-grouped **5-fold cross-validation on all
500 train+val recordings**, reported as out-of-fold (OOF) W-bMAE. The 40
test recordings are never used for tuning.

### 7.1 Baselines

| Model | Test W-bMAE |
|---|---|
| Constant 35 s (reproduces the official 60.7) | 60.74 |
| Elapsed time only (posterior of remaining time given window index) | 61.3 |
| Official best reference (REVE, W-bMAE-aware) | 55.9 |
| Boosted trees, current-window features + elapsed time | 54.1 |
| Boosted trees + causal context (moving averages, deviation from the recording's running baseline) | 51.9 |

The jump from 54.1 to 51.9 already shows the main lesson: **context from
the past windows of the same recording matters**. That points to a
sequence model.

### 7.2 Features ([muse/features.py](muse/features.py))

There are **210 numpy-only features per 5-s window**, computed from raw
µV.

**Signals (6):**

- the 4 channels;
- **AF7 − AF8**: horizontal eye movements, since slow rolling eye
  movements mark drowsiness;
- **TP9 − TP10**.

**Per signal (35 features):**

- log absolute and relative power in 10 bands from 0.3 to 30 Hz
  (slow-eye, delta, theta, alpha, sigma/spindle, beta);
- sleep ratios such as theta/alpha;
- spectral edge frequencies, entropy and centroid;
- Hjorth activity, mobility and complexity;
- amplitude statistics;
- 30–45 Hz power (muscle/EMG, which drops with sleep).

**Why these:** falling asleep shows falling **alpha**, rising
**theta/delta**, slow eye movements, and then spindles and K-complexes
(Ogilvie 2001; Hori's 9 stages).

The same function runs in training and inside `submission.py`, so the
features are bit-identical.

### 7.3 Core model: causal GRU + Bayes decoder (leaderboard 40.24)

**Network** ([train_gru.py](muse/train_gru.py)):

```text
features (210) → Dropout → Linear(→96) → GELU → LayerNorm ─┐
elapsed-time inputs: k/100, log(1+k)/5 ─────────────────────┴→ GRU(128) → [GRU out ‖ input] → Linear → logits
```

**Output:** a posterior over **21 classes of uncapped remaining time**,
up to 30 min.

- Uncapped targets let the model reason about how long the night will
  run, not just "≥ 600".
- The cap is applied only when decoding.

**Training:**

- cross-entropy, AdamW with a one-cycle schedule, 15 epochs;
- batches of 16 recordings;
- **augmentation:** Gaussian feature noise, plus **simulated channel
  loss**. With probability 0.15, every feature that depends on one random
  channel is set to its training mean, as preparation for sealed-phase
  dropouts.

**Decoder for the per-recording metric** ([mlib.decode](muse/mlib.py)):

- The metric weight of a window depends on the recording's total length
  N, which is unknown while streaming.
- But each candidate value `v` at window `k` *implies* a length
  `N = k + 1 + v/5`, and hence exact bin counts and an exact weight:

  ```text
  weight(v | k) = SEV_bin(v) / (#windows in that bin for length N) / Σ SEV over non-empty bins
  ```

- The prediction is the **weighted median** of the posterior under those
  weights.
- A **support constraint** drops values implying impossible lengths
  (outside 12–360 windows). That alone moved OOF from 40.90 to 40.30.

**Streaming wrapper** ([submission_cells_template.py](muse/submission_cells_template.py)):

- keeps a hidden state and window count per recording;
- reorders channels by name;
- detects dead or NaN channels (std < 0.1 µV) and maps their features to
  the training mean, as the augmentation did;
- implements `__deepcopy__` so fresh model copies stay independent.

**Selected configuration ablations (OOF):**

| Config | OOF |
|---|---|
| GRU 96, 15 epochs | 41.48 |
| **GRU 128, embedding 96** | **40.90** (40.30 with support constraint) |
| 10 / 20 epochs | 41.89 / 43.82 |
| Ordinal label smoothing; dropout 0.4; 2 layers | 42.38; 41.01; 41.51 |
| v2 features (414: 1-Hz PSD bins, sub-window dynamics) | 42.97 |

### 7.4 Round 2: what did *not* help

| Idea | OOF |
|---|---|
| Metric-weighted loss | 41.2–41.5 |
| Spindle / K-complex sub-second features | 41.76 |
| Post-N2 windows of training nights | 40.2–40.3 (noise) |
| Wider GRU (192) | 41.58 |
| Causal transformer | 43.2–43.6 |
| Raw-signal CNN + features (Kaggle GPU) | small gain, nothing in ensemble |
| Personal latency prior (participant identity) | no gain |
| **5-config GRU ensemble** | **39.56** OOF; 40.50 on the leaderboard (tie with single model) |

### 7.5 Round 3: the real gains, from label and curation structure

**1. The 30-s scoring grid.** For on-grid recordings, onset is a
multiple of 30 s from the start, so at window `k` the only possible
remaining times are:

```text
r = 30·m − 5·(k+1),   m = 1, 2, …     → one valid 5-s cell in every six
```

This was exploited in two ways.

**Phase input + fine classes.**

- Add `(k+1) mod 6` (one-hot) as an input.
- Use **5-s classes up to 2 min** (45 classes, `SLEEP_CLASSES=fine
  SLEEP_PHASE=1`).
- OOF ≈ 39.3. MAE in the last 40 s fell from 15.5 to 10.7.
- Both parts were needed: either alone gave 40.0–40.7.

**Lattice-mixture head** (`head: lattice`).

The output is a mixture:

```text
P(cell) = π · Lattice(m-th epoch boundary ahead)  +  (1 − π) · Coarse(off-grid)
```

- The lattice component puts all its mass on the exact valid cells; the
  coarse component covers off-grid recordings.
- It is trained with the exact likelihood of the true 5-s cell.
- **OOF 38.4–38.7**: the best single architecture.

**2. Trimmed recordings.**

- **The finding:** all 77 off-grid recordings start **15–25 min before
  N2**. They were evidently trimmed during curation.
- **How to detect it:**
  - A fresh device start has a settling transient in the first second;
    a trimmed start doesn't.
  - A logistic regression on **16 first-window statistics**
    (`features.start_features`) detects trimming.
  - Detection quality: OOF AUC 0.989, test AUC 1.000.
- **Before using this signal,** off-grid recordings scored about 46–49,
  against about 38 for on-grid ones.

**How the trim signal was used:**

| Way of using the trim signal | OOF | Leaderboard |
|---|---|---|
| 16 raw start features as GRU inputs | 38.77 | 40.84 |
| Gated mixture of experts | 39.2 | 41.1–41.5 |
| Hard support constraint (180–300 windows if trimmed) | worse | hurt by 14 misdetections |
| **Soft gate:** mix in the posterior restricted to 180–300-window recordings, weighted by P(trimmed) | **36.88** | **37.84** |

### 7.6 Final submissions

**`submissions/muse_lattice_tv.zip`: recommended, leaderboard 37.84, OOF
36.88.**

Recipe, recovered from the ZIP's `muse_ens.pt`:

| Group | Config (GRU hidden 128, emb 96, + …) | Classes | Env |
|---|---|---|---|
| 1 | base | 45 (fine) | `SLEEP_CLASSES=fine SLEEP_PHASE=1` |
| 2 | `dev: true` (deviation from running mean as extra inputs) | 45 | same |
| 3 | `post: "extra"` (extra "already in N2" class) | 45 | same |
| 4 | `drop: 0.4` | 45 | same |
| 5 | `layers: 2` | 45 | same |
| 6 | `head: "lattice"` | 21 | `SLEEP_PHASE=1` |
| 7 | `head: "lattice", drop: 0.4` | 21 | `SLEEP_PHASE=1` |

- Each group has 4 seeds, trained 15 epochs on train+val.
- **Trim gate:** logistic regression on 16 start features, for lengths
  180–300 windows.

**Inference pipeline:**

1. Compute the window's features.
2. Average each group's posterior over its seeds and map it onto 360
   cells of 5 s.
3. Average across groups.
4. Apply the soft trim gate.
5. Decode with the Bayes rule.

**Alternative: `muse_class_trim_tv.zip`.** Groups 1–5 plus the gate.
Leaderboard **37.52**, OOF 37.32.

**Ablation on the leaderboard set (streamed):**

| Build | All | On-grid | Off-grid |
|---|---|---|---|
| 5 class groups, no gate | 38.87 | 37.06 | 45.08 |
| 5 class groups + gate | 37.52 | 37.28 | 38.35 |
| 7 groups, no gate | 39.27 | 37.37 | 45.78 |
| 7 groups + gate | 37.84 | — | — |

**Checks done:**

- the official replay reproduces the leaderboard numbers;
- permuted channel order gives identical predictions;
- fresh model copies give identical predictions;
- a channel dead for a whole recording scores 36–39 rather than
  collapsing;
- inference takes about 3 min on CPU.

**Rebuilding from scratch** (CPU, 28 networks; budget a few hours):

```powershell
. .\tools\muse_env.ps1
python muse/export_post_n2.py      # once: post_{train,val}.npz for the post: "extra" group
$env:SLEEP_CLASSES="fine"; $env:SLEEP_PHASE="1"
python muse/train_final.py --groups muse/final_groups_class.json --out ..\data\muse_runs\final_class
Remove-Item Env:SLEEP_CLASSES
python muse/train_final.py --groups muse/final_groups_lattice.json --out ..\data\muse_runs\final_lattice
```

Both runs use `SLEEP_PHASE=1` and normalise on the same 500 recordings,
so `package_cells.py`'s consistency checks pass when their groups are
combined:

```powershell
python muse/package_cells.py --out ..\submissions\rebuild `
  --group ..\data\muse_runs\final_class\group_base.pt  (… one --group per group …) `
  --trim ..\data\muse_runs\trim_gate.npz
```

**Two pieces were added for the rebuild:**

- `trim_gate.npz` is extracted from the shipped ZIP by
  `muse/extract_trim_gate.py`.
- The group recipes are in `muse/final_groups_*.json`. `train_final.py
  --groups` now accepts a JSON file path, because Windows PowerShell
  mangles inline JSON.

---

## 8. Results at a glance

| Model | Data | Score |
|---|---|---|
| Constant 35 s | Muse LB | 60.7 |
| Sleep-EDF REVE LoRA (`reve_final_lora_r3.zip`) | Muse LB | 60.43 |
| Official best reference | Muse LB | 55.9 |
| Boosted trees + context | Muse test | 51.9 |
| Causal GRU, 8 seeds (`muse_gru_tv.zip`) | Muse LB | 40.24 |
| 5-config GRU ensemble (`muse_ens5_tv.zip`) | Muse LB | 40.50 |
| **9 groups, 6 with stacked REVE log-probs, + trim gate (`muse_reve_tv.zip`, round 4; see `summary.md`)** | **Muse LB** | **37.17** (OOF 36.37) |
| 7 groups + lattice + soft trim gate (`muse_lattice_tv.zip`) | Muse LB | 37.84 (OOF 36.88) |
| 5 class groups + soft trim gate (`muse_class_trim_tv.zip`) | Muse LB | 37.52 (OOF 37.32) |

"LB" is the warm-up leaderboard: 40 recordings, all from seen
participants, SE ≈ 2.4.

---

## 9. Risks, open questions and next steps

**1. The two biggest gains are dataset artefacts, not physiology.** The
30-s grid and the trimming come from how *this* deposit was scored and
curated.

- If the sealed cohort is scored on an epoch grid aligned to the
  recording start, the gains should carry over.
- If it is aligned differently (for example to lights-out, or with
  sub-epoch offsets), the lattice and phase gains (about 2 points) could
  vanish or turn into a penalty.
- If sealed recordings aren't trimmed, the gate stays off and does no
  harm. If they are trimmed differently, it could fire wrongly.
- **A hedge worth building:** a submission whose lattice weight is learned
  per recording rather than assumed.

**What the official [Scientific FAQ](reference/SCIENTIFIC_FAQ.md) settles:**

- Sealed streams also **start at the recording start** and stop at first
  N2, with no random start and no post-onset windows. Elapsed-window count
  and the epoch phase are therefore legitimate, and the phase is measured
  from the same origin.
- Whether the sealed *scoring grid* and *trimming* match the public
  release is not stated.
- Sealed **recording lengths are private**. The decoder's 12–360-window
  support and the trim gate's 180–300-window range are fitted to the
  public data.
- External public sleep data (NSRR etc.) is allowed but must be declared
  in the final method description.

**2. Unseen participants are half of the final score, and the public
leaderboard doesn't measure them.** Participant-grouped CV is the only
proxy for that half, so trust OOF over the leaderboard.

**3. Robustness to sealed-data noise.**

- Channel dropout is handled through the augmentation and the
  dead-channel mapping.
- Motion artefacts and impedance changes have not been explicitly
  stress-tested beyond a fully dead channel.

**4. Open modelling directions:**

- pretraining on other sleep datasets (HMC, PhysioNet 2018);
- trim log-odds as an input to the phase-aware variants (only the base
  config was tested: OOF 38.78);
- estimating the grid phase of off-grid recordings, which hasn't proved
  recoverable from the EEG so far.

**5. Housekeeping:**

- Commit `SUMMARY.md`, this file and the two recovered templates.
- Add the trim-gate extraction script and the groups JSON.
- `README.md`'s phase table still describes the warm-up as Sleep-EDF.

---

## 10. Glossary

| Term | Meaning |
|---|---|
| **N1 / N2 / N3, W, REM** | AASM sleep stages. N2 (spindles, K-complexes) marks established sleep. |
| **Epoch** | A 30-s scoring unit of the hypnogram. |
| **bMAE / W-bMAE** | MAE averaged over time-to-onset bins, unweighted / severity-weighted (10/5/3/1). |
| **OOF** | Out-of-fold: predictions on recordings held out from each training fold. |
| **Streaming** | Feeding windows one at a time in order, with model state kept within a recording. |
| **Posterior** | The model's probability distribution over remaining time. |
| **Weighted median** | The Bayes-optimal point prediction under a weighted absolute-error loss. |
| **Lattice** | The set of remaining times consistent with N2 on the 30-s grid. |
| **Trim gate** | The soft adjustment for recordings whose start was trimmed. |
| **Soup** | Averaging the weights of models fine-tuned from the same start. |
| **LoRA** | Low-rank adapters: fine-tune small added matrices instead of all weights. |
| **LLRD** | Layer-wise learning-rate decay. |
| **REVE / CBraMod** | EEG foundation models (pretrained transformers). |
| **BIDS** | Brain Imaging Data Structure, the folder and file convention of the dataset. |
| **NEMAR** | The UCSD archive hosting the dataset. |
| **Benchopt** | The benchmarking framework the competition runs submissions in. |
| **NeuralBench / neuralset / neuralfetch** | Meta's EEG task, data and fetching libraries that define the official task. |
