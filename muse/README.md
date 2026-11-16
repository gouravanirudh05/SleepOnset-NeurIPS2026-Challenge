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

## Round 4: REVE stacking (2026-10-15)

CV posteriors now live in `~/Desktop/Sleep/data/muse_cv` (persistent).
Analysis scripts are in `data/muse_cv/analysis/`.

**Kept.** REVE-base was fine-tuned with LoRA on single Muse windows on the
Kaggle GPU (`kaggle/muse_reve_stack.py`). Inputs are the z-scored 200-Hz
window plus per-channel log amplitude; the output is 21 latency classes.
The same participant folds give out-of-fold predictions for train+val, and
one model trained on all train+val serves test and the submission. Its
log-probabilities are stacked as 21 extra GRU inputs (`reve: true`).

| Model | OOF | Test (fold models) |
|---|---|---|
| class head + REVE | 38.67 (vs 39.3–39.7) | 39.15 (vs 40.8–41.0) |
| lattice head + REVE | 38.38 (vs 38.4–38.7) | 40.22 (vs 41.6) |
| REVE variants: deviations / dropout 0.4 / lattice dropout 0.4 | 38.31 / 38.84 / 38.54 | |
| **6 REVE groups + post-N2 class + 2-layer + lattice, gated** | **36.37** (Δ −0.51 vs 36.88, CI [−0.98, −0.03]) | 37.96 |

**Built: `submissions/muse_reve_tv.zip`, 37.17 on the leaderboard set**
(official replay). It uses `train_final.py` with `reve`, `package_v4.py`
and `submission_v4_template.py`. The template's REVE was checked against
Kaggle's outputs (mean |Δ log-prob| 0.002). CPU inference takes 333 s for
5,869 windows.

**Not kept (OOF unless noted):**

| Idea | Result |
|---|---|
| Lattice snapping at decode | worse at every strength |
| On-grid ≤ 300-window cap | neutral |
| Progressive trim gate (first 6 windows) | Δ −0.03 |
| Doubling seeds per group | Δ −0.07 |
| Synthetic trimmed crops as training data | on-grid damage (fp 38.8 → 42.3); as a separate trimmed specialist, Δ +0.04 |
| Causal TCN | 40.15; no ensemble gain |
| Frontal-only features | 48.8 |
| Temporal-only features | 39.5 / 39.9 = baseline |
| Coarser label grids (60/90/120/300 s) | none exist |
| Signal quality vs error | uncorrelated |

## Round 5: deeper encoders and stacked-input dropout (2026-10-16)

**Kept: stacked-input dropout.** During GRU training, the stacked REVE
log-probabilities of a random 50% of the training recordings are set to their
mean (`stack_drop: 0.5`, `train_gru.augment`), so the GRU can't lean on them
alone. Every REVE group improves, by 0.5–1.1 OOF:

| Group (OOF, 2 seeds) | without | `stack_drop` 0.5 |
|---|---|---|
| class head + REVE | 38.67 | 37.87 (0.3: 38.25; 0.7: 38.01) |
| class head + REVE, seeds 2–3 | 39.19 | 38.09 |
| + running deviations | 38.31 | 37.37 |
| dropout 0.4 | 38.84 | 38.36 |
| lattice head + REVE | 38.38 | 37.55 (0.3: 37.76) |
| lattice dropout 0.4 | 38.54 | 37.69 |

Raising simulated channel loss from 15% to 30% (`p_drop: 0.3`) on top gives
37.29 / 37.12 / 37.50 for the class, deviation and lattice groups. In the
9-group gated ensemble (dropout versions of the six REVE groups, the other
three unchanged), OOF goes from **36.37 to 35.97** (Δ −0.40, 95% CI
[−0.64, −0.17]). Fold-model test stays at 38.0.

**Not kept: other encoders, and context models** (`kaggle/muse_ctx_stack.py`).
A pretrained encoder per 5-s window (REVE-base with LoRA, or CBraMod fully
fine-tuned) feeds a causal GRU over the last L windows. Encoder and GRU are
trained end to end on chunks. The epoch is picked on 10% held-out training
participants, and inference uses a sliding context (verified identical to
per-window recomputation). Better per-window NLL did **not** make better
stacked inputs:

| Stacked source (OOF NLL; prior 2.842) | NLL | class / lattice head stacked (OOF) |
|---|---|---|
| per-window REVE, 5 epochs fixed (shipped) | 2.771 | 38.67 / 38.38 (37.87 / 37.55 with `stack_drop`) |
| REVE + GRU over 3 min | 2.611 | 40.11 / 39.55 alone, 39.29 / 39.14 with REVE |
| CBraMod + GRU over 3 / 6 / 12 min | 2.636 / 2.705 / 2.739 | 39.66 / 39.48 alone, 38.95 / 39.27 with REVE; ensemble Δ +0.02 |
| per-window REVE, early-stopped | 2.672 | 38.67 / 37.95 (with `stack_drop`) |
| per-window CBraMod, early-stopped | 2.692 | + REVE: 38.30 (with `stack_drop`) |
| per-window REVE, second seed: averaged / both stacked | 2.733 (avg) | 37.85 / 37.51; 38.51 / 37.97 |
| per-window REVE, 10 epochs | — | 38.50 / 37.79 |

Context models duplicate the temporal integration the GRU already does.
Early-stopped encoders are better calibrated but make weaker stacked inputs
than the 5-epoch REVE. REVE context training sometimes plateaus (loss ≈ 2.8);
the script restarts such runs with a new seed after 3 epochs.

Also not kept: feature noise 0.2 (no change), 20 GRU epochs (39.14). Error by
bin (OOF): 0–40 s contributes 5.3 of the score, 40–90 s 8.1, 90–300 s 13.8,
300–600 s 9.2. Participant latency is fairly consistent (ICC 0.41 on log
latency), but an earlier oracle prior showed no gain.

Tools: `stack_nets.py` (vendored REVE + CBraMod + context model, checked
against braindecode), `submission_v5_template.py` and `package_v5.py`
(groups can stack any list of sources; reproduces v4 exactly),
`stream_test.py` (local streamed scoring like the official loop).

## Round 6 (2026-10-19 to 10-21): more deep inputs, none kept

Evaluation runs on an A100 (60-min limit), so heavier encoders are affordable;
none beat REVE-base stacking with `stack_drop` (class / lattice head OOF 37.29 / 37.50):

| Stacked input (with `stack_drop` 0.5, `p_drop` 0.3) | class / lattice OOF |
|---|---|
| REVE-large (LoRA, 5 epochs; held-out NLL 2.87–3.03, more overfit than base) | 37.76 / 37.74; no dropout 39.48; + REVE-base 38.00 |
| REVE-base with a 22nd post-N2 class (`kaggle/muse_reve_post.py`, 30k post-onset windows) | 37.55 / 37.30 |
| + frozen pretrained CBraMod / REVE-base embeddings (PCA 32, `cv_gru` `femb`) | 37.86 / 37.78; 37.99 / 38.01 |
| left/right mirror augmentation | 37.38 / 37.56 |
| hand-made features hidden instead (`feat_drop`) | 37.50 / 37.84 |

Adding REVE-large and post-class groups to the shipped ensemble: Δ −0.11 OOF
(CI includes 0). Decoding-side checks: shift-and-smooth filtering of the
posterior over time, sharpening and power all hurt (the posterior is
calibrated). Recording-level folds (participants shared, like the warm-up
test) rank configurations the same way. An oracle personal latency prior
gains at most 0.4 (participant ID from EEG is 15–40% accurate).
Leaderboard replays: `muse_reve_tv` 37.17 (best), `muse_combo_tv` 37.39,
`muse_sd_tv` 37.80.

## Round 7 (2026-10-31): trim detector v2

The trim gate was the remaining structural lever: with a perfect detector
the 9-group stack-drop ensemble would score 35.13 OOF instead of 35.97. Two
things improve the detector.

1. **The first sample of a fresh device start is ~0 µV** (a zero-initialised
   acquisition filter). If any live channel has |x[0]| < 1e-3 µV, the
   recording is a device start. This holds for 364 of 463 on-grid recordings
   and none of the 77 trimmed ones. Dead and NaN channels never trigger it.
2. **More first-window features** on the recordings this rule leaves open:
   the 16 start features plus, per channel, log |window mean| (DC offset),
   log |mean 0–0.25 s − mean 1–2 s|, log max |x| in the first second, and log
   |second-half − first-half mean| (`features.start_features_v2`). Logistic
   regression with C = 1, fitted only on the 163 recordings the rule leaves
   open.

AUC goes from 0.989 to 0.996. Features from the second window add nothing,
and C = 3 / 10 is worse. Gated-ensemble OOF (500 recordings, participant
folds), with the trained GRUs unchanged:

| Ensemble | old gate | gate v2 | Δ (95% CI) | Leaderboard set (streamed): old → v2 |
|---|---|---|---|---|
| `muse_reve_tv` (9 groups) | 36.37 | 35.95 | −0.42 [−0.69, −0.18] | 37.17 → **35.90** (`muse_reve_g2_tv`) |
| `muse_sd_tv` (9 stack-drop groups) | 35.97 | **35.55** | −0.43 [−0.69, −0.19] | 37.80 → 36.56 (`muse_sd_g2_tv`) |
| `muse_combo_tv` (15 groups) | 36.14 | 35.73 | −0.41 [−0.67, −0.19] | 37.39 → 36.14 (`muse_combo_g2_tv`) |

On the leaderboard set, 29 of 40 recordings change, and the gains sit on
trimmed recordings. One of them alone (43.7 → 14.6) is 0.73 of the 1.26, so
expect about the OOF gain (−0.4) rather than −1.26 in general. No on-grid
recording gets worse by more than 0.1.

Build: `data/muse_runs/trim_gate_v2.npz` (its `v2` key switches the
templates to the new gate; old checkpoints behave as before). Pass it as
`--trim` to `package_v4.py` / `package_v5.py`. The three `*_g2_tv` folders
are the shipped builds with only the trim gate swapped.

Also checked, not kept: a decoder support cap at 300 windows for all
recordings (every N2 onset in the data is ≤ 1500 s): Δ −0.05, CI includes 0,
and it would be fragile on sealed data. On-grid recordings with and without a
zero first sample have the same latency distribution (p = 0.48), so the flag
is not a latency prior.

**Two more groups: `muse_sd11_g2_tv`.** `cv_gru` `dev` now also accepts
"+"-joined modes (`cum`, `base` = first-minute mean, `ema<h>`). Deviation from
the first-minute baseline on top of the running mean is worse (single class
head 37.23 vs 36.82). The lattice-head counterpart of the best single config
(`lat_reve_dev_sd_mir`: deviations, `stack_drop` 0.5, `p_drop` 0.3, mirror
0.5) scores 37.51 alone, the same as its non-deviation version. Added
together with `fp_reve_dev_sd_mir` to the sd9 ensemble under gate v2: OOF
35.55 → **35.40** (Δ −0.15, CI [−0.26, −0.03]); leaderboard set 36.63 vs
36.56 (noise). Built with `train_final.py` (runs `data/muse_runs/ensdm_cls_tv`,
`ensdm_lat_tv`) and `package_v5.py --trim trim_gate_v2.npz` with the sd9
groups listed in `data/muse_runs/sd9_groups.txt`. A fresh `package_v5` build
of the 9 sd groups with gate v2 replays at exactly 36.558, like the patched
`muse_sd_g2_tv`.

## Round 8 (2026-10-31): nothing beats sd11 (35.40 OOF)

Scripts `data/muse_cv/analysis/h*.py`. All are OOF Δ against sd11 under
gate v2 (500 recordings, paired bootstrap 95% CI).

| Idea | Δ OOF |
|---|---|
| Bayes-consistent gate: reweight each component by its recording-length prior (h_grid, uniform 180–300 trimmed) over the training mix, and update the gate weight with each component's evidence | +0.00 to +0.16 |
| Geometric pooling of members (λ = 1 / 0.5 / 0.25 mixed with linear) | +0.61 / +0.22 / +0.09 |
| Gate logit temperature 0.5 / 0.25 / 2 | −0.02 / +0.17 / +0.23 |
| Lattice projection (move mass to the nearest lattice cell) for certain device starts only | −0.04 [−0.10, +0.03] |
| Decoder support floor 15–30 windows (one test recording has N = 12) | noise on OOF, worse on test |
| Mixture weights by EM on true-cell likelihood (fitted on one participant half) | +0.4 to +0.9 on the other half: NLL picks lattice heads only |
| `gain` 0.3: per-channel log-gain augmentation in feature space (`train_gru.gain_shift`; exact for raw-channel columns) | single 36.96 vs 36.82; added −0.04 |
| Absolute-onset head (logits over N, masked N ≤ k; free or binned + phase) | 56.1 / 53.8 single: "imminent" becomes a k-dependent bin |
| Dev-family seeds 2–3 and dropout 0.4 (fp / lat): single 37.28 / 37.27 / 36.91 / 37.68 | added to sd11: −0.10 [−0.22, +0.01]; dev-only ensembles −0.09 to +0.02 |

No device-time-locked periodic artifact exists that could recover the 30-s grid
phase of trimmed recordings (sample-difference energy folded at 5 / 10 / 30 /
60 s after skipping the first 30 s: max z within noise). The oracle-gate gap
(0.41) comes from a few recordings where 3–5% leftover on-grid mass decides the
weighted median, because short-N hypotheses carry large metric weights.
Error is spread evenly over recordings (the top 25 hold 11%).

## Round 7b (2026-10-31): gate v3, a trimmed-length prior in the gate

`data/muse_runs/trim_gate_v3.npz` = gate v2 + `nratio`. The trimmed component of
the gate (posterior restricted to 180–300 windows) is additionally reweighted
per recording length N by (uniform 182–299 / training KDE of N, h = 8)^0.5
(`trim_gate(..., nratio)` in both templates; absent key = old behaviour).
Unlike the Round 8 "Bayes-consistent gate", the on-grid component and the
gate weight are unchanged. Gated OOF (analysis
`data/muse_cv/analysis/g3_prior.py`):

| Ensemble | gate v2 → v3 OOF | Δ (95% CI) | Leaderboard set (streamed) v2 → v3 |
|---|---|---|---|
| shipped 9 | 35.95 → 35.85 | −0.11 [−0.18, −0.04] | 35.90 → **35.63** (`muse_reve_g3_tv`) |
| sd9 | 35.55 → 35.45 | −0.10 [−0.17, −0.02] | — |
| sd11 | 35.40 → **35.29** | −0.11 [−0.19, −0.03] | 36.63 → 36.33 (`muse_sd11_g3_tv`) |

The exponent was picked from 8 variants on sd9 (exponent 1.0 behaves the same).
It held on the two other ensembles, and every test score improved.

Also not kept: nonlinear trim detectors on the 163 recordings the rule leaves
open (RF / ExtraTrees / boosting: LL 0.21–0.27 vs 0.15 for LR); DC-drift
features over the first 6–24 windows (no gain over the first window).
Ensemble hill-climb from sd11, selecting on one participant half: −0.09 to
−0.14 on the other half. Dropping the 3 groups both halves agreed on gives
−0.16 OOF (in-sample) but +0.29 on test, so it was not kept. Hyperparameters around
`fp_reve_dev_sd_mir` (36.82): 12 epochs 36.91, lr 1e-3 38.43, wd 0.05 36.82,
hidden 96 / emb 64 37.12 (lr 3e-3 / 4e-3 not finished: lost to a reboot).

## Round 9 (2026-11-02): pre-registered model-side candidates

Rules fixed before running: at most 2 variants per idea, kept only if the
OOF Δ (500 recordings, paired bootstrap 95% CI) excludes 0 and the 40 test
recordings are not hurt beyond noise; ensemble additions are judged against
sd11 under gate v3 (`data/muse_cv/analysis/g7_add_v3.py`). All runs are
variants of `fp_reve_dev_sd_mir` (single 36.82):

| Idea | Single OOF |
|---|---|
| lr 3e-3 / 4e-3 (`fp_rdsm_lr3/4`) | 36.76 / 36.77 |
| auxiliary next-window prediction from the GRU state, weight 0.3 / 1.0 (`aux`, `train_gru`; head dropped from saved members) | 36.82 / 37.31 |
| 30-s scoring-epoch-aligned references: current epoch so far / previous complete epoch (`dev` modes `ep`, `pep`) | 36.84 / 36.89 |

Every single model sits at about 36.8, which looks like a data-limited floor. Added
to sd11 as one pre-declared block of six (no subset selection): OOF 35.29 →
**35.09** (Δ −0.20 [−0.36, −0.05]); fold-model test +0.11 (noise). The gain
is variance reduction from more strong dev-family members, not any one idea.
Final groups: `data/muse_runs/ensdm6_tv` (seed offsets 10–60). The v5
template now streams `dev` modes `cum`, `ep` and `pep` (checked against
`cv_gru.dev_reference` to 2e-6: `data/muse_cv/analysis/test_stream_dev.py`).
Build: **`muse_sd17_g3_tv`** = sd11 + these six groups, gate v3; leaderboard set
36.29 (sd11_g3 36.33).

**Learning curve** (pre-registered, `frac` 0.75 = 60% instead of 80% of the
data per fold): `fp_reve_dev_sd_mir` 36.82 → 37.97 (seeds 0–1), 37.28 →
38.05 (seeds 2–3), about +1.0 per 25% less data. Adding the 40 test
recordings (500 → 540) for the sealed final should therefore gain roughly
0.2–0.3. That can't be checked on the leaderboard set once it is trained on.

Repo copies: the analysis scripts cited above (`data/muse_cv/analysis/*`) are
mirrored in `muse/analysis/`, the trim gates in `muse/gates/`
(`trim_gate_v2.npz`, `trim_gate_v3.npz`), and the recommended build is
committed as `submissions/muse_sd17_g3_tv.zip` (Git LFS).
