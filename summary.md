# Track 03 (Sleep Onset): summary of approaches

The task is to predict the seconds remaining until the first N2 sleep epoch
(capped at 600 s) from 5-s EEG windows. Lower is better for every score in
this file.

**Status (2026-11-03).** [`submissions/muse_sd17_g3_tv.zip`](submissions/muse_sd17_g3_tv.zip):
sd11 + six pre-registered dev-family groups (`muse/README.md`, Round 9),
**35.09 OOF** (best on held-out data), 36.29 on the leaderboard set.
Recommended for the sealed phase; `muse_reve_g3_tv` (35.63) remains the
lowest leaderboard-set replay.

**Status (2026-11-01).** Gate v3 (`muse/README.md`, Round 7b) adds a further
−0.11 OOF: [`submissions/muse_reve_g3_tv.zip`](submissions/muse_reve_g3_tv.zip)
**35.63** on the leaderboard set (best), and
[`submissions/muse_sd11_g3_tv.zip`](submissions/muse_sd11_g3_tv.zip) 36.33 on the
leaderboard set / **35.29 OOF** (best on held-out data; recommended for the
sealed phase).

**Status (2026-10-31).** Trim detector v2 (device-start first-sample rule +
more start features; `muse/README.md`, Round 7) improves every build by
0.42 OOF, with the trained models unchanged:

- [`submissions/muse_reve_g2_tv.zip`](submissions/muse_reve_g2_tv.zip):
  **35.90** on the leaderboard set (local streamed replay; the same tool
  reproduces the official 37.17 for `muse_reve_tv`), 35.95 OOF.
- [`submissions/muse_sd_g2_tv.zip`](submissions/muse_sd_g2_tv.zip): 36.56
  on the leaderboard set, **35.55 OOF** (best on held-out data).
- [`submissions/muse_combo_g2_tv.zip`](submissions/muse_combo_g2_tv.zip):
  36.14 on the leaderboard set, 35.73 OOF.
- [`submissions/muse_sd11_g2_tv.zip`](submissions/muse_sd11_g2_tv.zip):
  sd9 + two deviation/mirror groups, 36.63 on the leaderboard set,
  **35.40 OOF** (best on held-out data; recommended for the sealed phase).

Earlier status (2026-10-15):

- [`submissions/muse_reve_tv.zip`](submissions/muse_reve_tv.zip):
  **37.17** on the leaderboard set (official replay), 36.37 on held-out
  data.
- [`submissions/muse_class_trim_tv.zip`](submissions/muse_class_trim_tv.zip):
  37.52 on the leaderboard (confirmed), 37.32 on held-out data.
- [`submissions/muse_lattice_tv.zip`](submissions/muse_lattice_tv.zip):
  37.84 on the leaderboard (confirmed), 36.88 on held-out data.

For comparison, the official best reference is 55.9 and a constant
prediction scores 60.7.

---

## 1. How the task changed

| Phase | Data | Input | Metric | Evaluation |
|---|---|---|---|---|
| Warm-up v1 (until Oct 13) | Sleep-EDF, 16-subject test split | 2 ch (Fpz-Cz, Pz-Oz), 120 Hz, robust-scaled | bMAE over all windows | windows scored independently |
| **Warm-up v2 (current)** | **Muse (NEMAR nm000287)**, 40 test recordings | **4 ch (TP9, AF7, AF8, TP10), 128 Hz, raw µV** | **W-bMAE per recording, averaged** (bin weights 10/5/3/1) | **streamed**: one window at a time, past context allowed, `reset_state()` per recording |
| Sealed (final) | private Muse cohort | as v2 | W-bMAE, seen/unseen participants macro-averaged | streamed |

We found the switch from the leaderboard numbers. `reve_ft_final.zip`
replayed at bMAE 112.2 locally but scored 72.18 on the leaderboard, and our
two 2-channel-only submissions scored 455 and 471. The old Sleep-EDF
submissions also clamped the input at ±20, which destroys raw µV Muse data.

Leaderboard results of the Sleep-EDF-era uploads:

| Upload | Leaderboard (Muse W-bMAE) |
|---|---|
| `reve_ft_final.zip` | 72.18 |
| `reve_final_lora_r3.zip` | 60.43 |
| `reve_lora_mt_r5.zip` | 61.49 |
| `spec_cnn_v1.zip` / `reve_sleepedf_v2.zip` | 471.33 / 455.68 (2-channel-only models, broken on Muse input) |

---

## 2. Sleep-EDF era (warm-up v1, now obsolete)

Scores are test-split bMAE. Full details are in
[`experiments/RESEARCH.md`](experiments/RESEARCH.md).

**Before this session:**

| Approach | Test bMAE |
|---|---|
| Spectral features + logistic regression | 117.3 |
| AttnSleep / U-Sleep / DeepSleepNet | 119–122 |
| CBraMod, fine-tuned | 116.6 |
| REVE-base, fully fine-tuned, 5-seed soup, train+val (`reve_ft_final.zip`) | 112.2 |

**Round 3:**

- **LoRA fine-tuning of REVE** (r = 16 on the attention projections, 5 seeds
  averaged into one model): **107.5** (`reve_lora_r3.zip`). Final model +
  LoRA ensemble: 109.4.
- **Full fine-tuning without layer-wise LR decay:** unstable; one seed
  diverged.
- **Test-time augmentation:** no gain.
- **Decision rule:** decoding for bMAE instead of W-bMAE costs 15 points of
  W-bMAE (77 vs 62). This led to automatic metric selection in later
  templates.
- **Tuning decoder weights on val:** did not transfer to test.
- **Sleep-EDF telemetry nights as extra subjects:** hurt (spectral proxy
  117.4 → 126.4), because pre-sleep wake differs between hospital and home.

**Rounds 4–6:**

| Idea | Result |
|---|---|
| Random-offset crops from the continuous nights | neutral |
| Uncapped targets (classes up to 1200 s) | moved error between bins; worse on test even after recalibration |
| Multi-task: re-onset episodes (121k windows) + W/N1 stage head | val −4.1 (significant), test flat; LoRA + multi-task ensemble 107.9 |
| REVE-large (390M), LoRA ± multi-task, train-only | val 112.7 / test 106.7; never trained on train+val before the task switched |

---

## 3. Muse era (warm-up v2)

**Setup:**

- **Environment:** conda env `ni26-muse` (NeuralBench 0.4.0). The original
  `neural-interfaces26` env is untouched.
- **Code:** the latest official code is cloned at
  `../2026-competition-latest`.
- **Data:** 412 train / 88 val / 40 test recordings, exported through the
  official streamed task (`muse/export_muse.py`). The 40 test recordings are
  the leaderboard set: never trained on, never tuned on.
- **Model selection:** participant-grouped 5-fold CV on all 500 train+val
  recordings, reported as **OOF** (out-of-fold).
- **Leaderboard noise:** the standard error of a leaderboard score is about
  **2.4** (per-recording spread ±15 over 40 recordings), so differences
  under about 1 point are invisible there.

### 3.1 Baselines

| Model | Val | Test |
|---|---|---|
| Constant 35 s (reproduces the official 60.7) | 62.7 | 60.74 |
| Elapsed time only (posterior of remaining time given window index) | 57.9 | 61.3 |
| Boosted trees, current-window features + elapsed time | 50.0 | 54.1 |
| Boosted trees + causal context (EMAs, running-baseline deviations) | 45.1 | 51.9 |

### 3.2 Core model (round 1, `muse_gru_tv.zip`: 40.24 on the leaderboard set)

- **Features** (`muse/features.py`): 210 per 5-s window from raw µV. They
  cover the 4 channels plus AF7−AF8 (eye movements) and TP9−TP10: log
  absolute and relative power in 10 bands, sleep ratios, spectral
  edge/entropy/centroid, Hjorth parameters, amplitude and EMG.
- **Causal GRU** (`muse/train_gru.py`): input is the features plus elapsed
  time. Output is a posterior over 21 classes of uncapped remaining time
  (up to 30 min). Training uses feature noise and simulated loss of a
  channel; 15 epochs.
- **Bayes decoder for the per-recording metric**: a weighted median, where
  each class is weighted by severity ÷ the number of windows its bin will
  hold in this recording. A support constraint drops classes that imply an
  impossible recording length.
- **Streaming template:** per-recording hidden state, deepcopy-safe,
  reorders channels by name, maps a dead/NaN channel to the training mean.

| Config (OOF, 500 recordings) | W-bMAE |
|---|---|
| GRU 96, 15 epochs | 41.48 |
| **GRU 128, embedding 96** | **40.90** (40.30 with support constraint) |
| 10 / 20 epochs | 41.89 / 43.82 |
| Ordinal label smoothing; dropout 0.4; 2 layers | 42.38; 41.01; 41.51 |
| Running-baseline deviation inputs | 40.89 |
| v2 features (414: 1-Hz PSD bins, sub-window dynamics, eye/coupling) | 42.97 |
| Temperature / far-bin weight re-tuning | defaults optimal |

### 3.3 Round 2: ideas that did not beat the core model

| Idea | OOF | Note |
|---|---|---|
| Metric-weighted loss (α = 0.5 / 1) | 41.52 / 41.21 | worse |
| Spindle / K-complex sub-second features (v3) | 41.76 | worse |
| Post-N2 windows of training nights (as "0 s" / extra class) | 40.31 / 40.17 | noise |
| Wider GRU (192) | 41.58 | worse |
| Causal transformer | 43.2–43.6 | worse; no ensemble gain |
| Raw-signal CNN + features (Kaggle GPU, fp16) | 42.08 vs 42.73 control | small; nothing in ensemble |
| Personal latency prior (oracle participant identity) | 41.14 vs 40.96 | no gain, so dropped |
| **5-config GRU ensemble** (`muse_ens5_tv.zip`) | **39.56** | 40.50 on the leaderboard set |

### 3.4 Round 3: label and curation structure (the gains)

**1. The 30-s scoring grid.** In 463 of 540 recordings, the N2 onset is an
exact multiple of 30 s from the recording start (epoch scoring). Near
onset, the remaining time therefore takes lattice values `30·m − 5·(k+1)`.

| Model | OOF | Note |
|---|---|---|
| + epoch-phase input `(k+1) mod 6` and 5-s classes up to 2 min | 39.72 / 39.26 | about −1; last-40-s MAE 15.5 → 10.7 |
| 5-s classes only / phase only | 40.65 / 40.00 | both parts needed |
| **Lattice-mixture head**: "N2 at the m-th epoch boundary" (exact lattice) + coarse off-grid component, exact cell likelihood | **38.74 / 38.36** | best single architecture |
| Phase variants: deviations / post-N2 class / dropout 0.4 / 2 layers / 20 epochs | 39.42 / 38.76 / 39.84 / 40.57 / 42.29 | ensemble members |
| Rolling 30-s spectral inputs | 39.93 | no gain |
| Lattice + spindle/K-complex features; lattice + dropout 0.4 | 38.87; 38.88 | no gain |
| Raw CNN on GPU, fp32: 5-s / 30-s context | 40.03 / 41.02 vs 40.87 control | adds nothing to ensemble |
| Ensemble: lattice + 5 phase class-head variants | 37.80–37.85 | |

**2. Trimmed recordings.** All 77 off-grid recordings start **15–25 min
before N2**. They were evidently trimmed during curation. The first window
shows it: a fresh device start has a settling transient, while a trimmed
start doesn't. A logistic regression on 16 first-window statistics
detects this (OOF AUC 0.989, test AUC 1.000). Before this, off-grid
recordings scored about 46–49, against about 38 for on-grid ones.

| Way of using the trim signal | OOF | Leaderboard set |
|---|---|---|
| 16 raw start features as GRU inputs | 38.77 (lattice) | 40.84; fixed off-grid, hurt on-grid |
| Gated mixture of experts (P(on-grid) chooses lattice vs continuous) | 39.2 | 41.1–41.5 |
| Single log-odds input | 38.29–38.78 | 40.45 (class head) |
| Hard support constraint (180–300 windows if trimmed) | worse (37.8 → 40.3) | better; hurt by 14 misdetections |
| **Soft gate: mix in the restricted posterior with weight P(trimmed)** | **36.88** (7-group ensemble) | **37.84** |

Ablations of the final build, streamed on the leaderboard set:

| Build | W-bMAE | on-grid | off-grid |
|---|---|---|---|
| 5 class groups, no gate | 38.87 | 37.06 | 45.08 |
| 5 class groups + gate (`muse_class_trim_tv.zip`) | 37.52 | 37.28 | 38.35 |
| 7 groups, no gate | 39.27 | 37.37 | 45.78 |
| 7 groups + gate (`muse_lattice_tv.zip`) | 37.84 | — | — |

### 3.5 Final submissions

`muse_lattice_tv.zip` contains:

- 5 class-head groups (phase + 5-s classes): base, deviation inputs,
  post-N2 class, dropout 0.4, 2 layers;
- 2 lattice-head groups;
- 4 seeds per group, all trained on train+val;
- the soft trim gate.

Group posteriors are mapped onto 5-s cells and averaged, then passed
through the Bayes decoder.

Checks:

- The official benchopt replay from a read-only folder reproduces 37.84
  (and 37.52 for the class-only build).
- Permuted channel order gives identical predictions.
- Fresh model copies give identical predictions.
- A channel dead for a whole recording scores 36–39 instead of collapsing.
- Inference takes about 3 min on CPU for 5,869 windows.

**Risk:** both structural gains rely on how this dataset was scored and
curated. They use only elapsed time and the first window of past EEG,
which the rules allow. If the sealed data is curated differently, the trim
gain may shrink. If sealed recordings simply aren't trimmed, the gate stays
off and does no harm.

---

### 3.6 Round 4: REVE stacking

A pretrained EEG foundation model adds information the hand-made features
lack. REVE-base was fine-tuned with LoRA on single windows on the Kaggle
GPU. Its out-of-fold log-probabilities are stacked as GRU inputs: class
head 39.3–39.7 → 38.67, and the gated ensemble 36.88 → **36.37** (CI
excludes zero). The packaged build `muse_reve_tv.zip` replays at
**37.17**. Its REVE is vendored in plain PyTorch with LoRA merged, and was
checked against Kaggle's outputs.

Also tried this round, without gain: lattice snapping at decode; an on-grid
length cap; a progressive trim gate; doubling seeds; synthetic trimmed
nights; a causal TCN; frontal-only or temporal-only feature subsets.
Details are in [`muse/README.md`](muse/README.md).

## 4. Where things live

| What | Path |
|---|---|
| Muse pipeline and detailed log | [`muse/`](muse/), [`muse/README.md`](muse/README.md) |
| Sleep-EDF research log | [`experiments/RESEARCH.md`](experiments/RESEARCH.md) |
| Kaggle scripts (REVE rounds 3–6, Muse CNN) | [`kaggle/`](kaggle/) |
| Submissions | [`submissions/`](submissions/) |
| Muse data / arrays / trained runs | `~/Desktop/Sleep/data/muse`, `data/muse_arrays`, `data/muse_runs` |
| Kaggle (private) | datasets `sleep-onset-sleepedf-windows`, `sleep-onset-muse-windows`; kernels `sleep-onset-reve-r3…r6`, `sleep-onset-muse-cnn`, `-cnn2` |

## 5. Open directions

- Pretraining on the other recommended sleep datasets (HMC, PhysioNet
  2018). The montages differ, so the gain is uncertain.
- Training the phase-aware class-head variants with the trim log-odds input
  (only the base config was tested: OOF 38.78), as further ensemble members.
- A per-recording estimate of the scoring-grid phase for off-grid
  recordings. This was not found to be recoverable from the EEG.
