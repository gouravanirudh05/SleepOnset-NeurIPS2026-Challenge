# Muse streamed sleep onset (current warm-up)

The Track 03 warm-up now scores the public **Muse** data (NEMAR nm000287), not
Sleep-EDF: 4 channels (TP9, AF7, AF8, TP10) at 128 Hz, unfiltered, in µV.
Each recording is streamed one 5-s window at a time, in order, from its start
to its first N2 epoch. Every recording gets a fresh copy of the model
(`reset_state()` is called), and the score is the **per-recording W-bMAE
averaged over recordings**. The 40 test recordings are the leaderboard set.
Official code: `../../2026-competition-latest/tracks/sleep_onset`.

| Model | Test (= leaderboard set) W-bMAE |
|---|---|
| Constant 35 s (official reference) | 60.7 |
| Official best (REVE, W-bMAE-aware) | 55.9 |
| `reve_final_lora_r3.zip` (Sleep-EDF model, on the leaderboard) | 60.43 |
| **`muse_gru_tv.zip`: causal GRU, 8 seeds** | **40.24** |
| `muse_ens5_tv.zip`: 5 GRU configs × 4 seeds | 40.50 |

## Approach

1. `features.py`: 210 features per 5-s window, computed from raw µV. They cover
   the 4 channels plus AF7−AF8 (slow eye movements) and TP9−TP10: log
   absolute and relative power in 10 bands, sleep ratios, spectral shape,
   Hjorth parameters, amplitude and EMG.
2. `train_gru.py`: a causal GRU over each recording's window sequence, with
   elapsed time as an input. It outputs a posterior over the **uncapped**
   remaining time (21 classes, up to 30 min). Training uses feature noise
   and simulated channel loss. The final model is 8 seeds trained on
   train+val, 15 epochs each.
3. `mlib.decode`: the Bayes decision for the per-recording metric. It is the
   weighted median of the capped class values, where each class is weighted
   by severity ÷ (windows its bin will hold in this recording). Classes that
   imply an impossible recording length (outside 12–360 windows) are dropped.
4. `submission_template.py`: streaming inference that keeps the hidden state
   and window count per recording. Dead or NaN channels are mapped to the
   training mean, as the augmentation did.

Selection used participant-grouped 5-fold cross-validation on train+val (500
recordings). Never tune on the 40 test recordings.

| Config (5-fold out-of-fold, 500 recordings) | W-bMAE |
|---|---|
| GRU 96 / 15 epochs | 41.48 |
| **GRU 128, embedding 96 / 15 epochs** | **40.90** |
| 10 / 20 epochs | 41.89 / 43.82 |
| + running-baseline deviations; 2 layers; dropout 0.4 | 40.89; 41.51; 41.01 |
| v2 features (414); ordinal label smoothing | 42.97; 42.38 |
| + support constraint in the decoder | 40.30 |
| Boosted trees + context features (val / test) | 45.1 / 51.9 |

## Commands (conda env `ni26-muse`, NeuralBench 0.4.0)

```bash
python muse/export_muse.py --data ~/Desktop/Sleep/data/muse --out ~/Desktop/Sleep/data/muse_arrays
python muse/cv_gru.py --name h128 --cfg '{"hidden": 128, "emb": 96}' --out <dir>
python muse/train_gru.py --trainval --seeds 0 1 2 3 4 5 6 7 --epochs 15 \
    --cfg '{"hidden": 128, "emb": 96}' --out ~/Desktop/Sleep/data/muse_runs/gru_h128_tv_8s
python muse/package_muse.py --run ~/Desktop/Sleep/data/muse_runs/gru_h128_tv_8s --out submissions/muse_gru_tv
# official streamed replay (data home holds neural_compet -> data/muse)
cd ../2026-competition-latest/tracks/sleep_onset && BENCHOPT_DATA_HOME=~/Desktop/Sleep/data/muse_home \
  COMPET_SUBMISSION_DIR=<unzipped dir> benchopt run . -d Interaxon2026Muse -s <unzipped dir>/submission.py
```

## Round 2: attempts to go below 40 (2026-10-14)

All rows are 5-fold participant-grouped out-of-fold (OOF) results on 500
recordings, decoded with the support constraint. The best single config is
40.30. A re-run of it with new seeds gave 40.77, so differences under about
0.5 are noise. The leaderboard (40 recordings) has a standard error of 2.4.

| Idea | OOF | Verdict |
|---|---|---|
| Metric-weighted loss (α = 0.5 / 1, decode with 1 − α) | 41.52 / 41.21 | worse |
| Spindle and K-complex sub-second features (v3) | 41.76 | worse |
| Post-N2 windows of training nights as "0 s" / as an extra class | 40.31 / 40.17 | noise |
| Wider GRU (192) | 41.58 | worse |
| Causal transformer (96 / 96 + dropout 0.4) | 43.23 / 43.57 | worse alone, no ensemble gain |
| Raw-signal CNN + features + GRU (Kaggle GPU; same-run features control 42.73) | 42.08 | small gain; +GRU ensemble −0.2 (not significant) |
| Oracle personal latency prior (recording-level folds, 41.14 vs 40.96 without) | — | no gain, so participant identification was dropped |
| **5-config ensemble (h128, +deviations, +post-N2 class, dropout 0.4, 2 layers)** | **39.56** | −0.75 vs best single, 95% CI [−1.21, −0.32] |

The ensemble is the better model on held-out data. On the 40 leaderboard
recordings it replays at 40.50, against 40.24 for the single model: the same
within noise. `train_final.py`, `package_ens.py` and
`submission_ens_template.py` build it. Streamed predictions match the
training-side posteriors exactly.

## Round 3: label and curation structure (2026-10-14)

Two properties of the data explain most of the remaining gain. Both are used
only through the elapsed window count and the first window of the
recording, i.e. past EEG.

1. **The N2 onsets sit on a 30-s scoring grid from the recording start** in
   463 of 540 recordings. On those, the remaining time at window k is
   `30·m − 5·(k+1)`. Inputs: the window's epoch phase `(k+1) mod 6`.
   Outputs: 5-s classes up to 2 min (`SLEEP_CLASSES=fine SLEEP_PHASE=1`),
   or the **lattice-mixture head**. That head predicts "N2 at the m-th
   epoch boundary ahead" (exact lattice values) mixed with a coarse
   off-grid component, trained with the exact cell likelihood
   (`head: lattice`).
2. **Trimmed recordings are off the grid and all start 15–25 min before N2.**
   A fresh device start shows a settling transient in the first second;
   a trimmed start doesn't. A logistic regression on 16 first-window
   statistics detects this (OOF AUC 0.989, test AUC 1.000). The decoder
   mixes in the posterior restricted to 180–300-window recordings, weighted
   by P(trimmed). A hard switch hurt: 14 OOF detection errors, including
   short on-grid nights.

| Model (OOF = 500 recordings, participant-grouped) | OOF | Leaderboard set |
|---|---|---|
| Round-2 ensemble (`muse_ens5_tv.zip`) | 39.56 | 40.50 |
| Phase + 5-s classes, single | 39.3–39.7 | — |
| Lattice-mixture head, single | 38.4–38.7 | — |
| 7 groups (5 phase/5-s class heads + 2 lattice heads) | 37.85 | 39.27 (no gate) |
| **+ soft trim gate → `muse_lattice_tv.zip`** | **36.88** | **37.84** |
| 5 class-head groups + soft trim gate → `muse_class_trim_tv.zip` | 37.32 | 37.52 |

Tried and not kept: rolling 30-s spectral inputs (39.93); spindle and
K-complex features with the lattice head (38.87); a gated mixture of experts
with the trim probability as the gate (39.2); 16 raw start features as GRU
inputs (better off-grid, worse on-grid); raw CNN encoders on Kaggle GPU (5 s:
−0.8 vs its control but nothing in the ensemble; 30-s context: no gain);
re-tuning the decoder (defaults optimal).

Build: `train_final.py` (class groups with `SLEEP_CLASSES=fine SLEEP_PHASE=1`,
lattice groups with `SLEEP_PHASE=1`), trim gate fitted on train+val
(`data/muse_runs/trim_gate.npz`), `package_cells.py --trim ...` with
`submission_cells_template.py`. A dead channel in the first window is
neutral in the gate.
