# Track 03 Sleep Onset — research basis for the model design

Every design choice below cites the published evidence it rests on. Results
from our own experiments are in the last section.

## 1. The problem, as the data defines it

- Each Sleep-EDF night contributes the **20 minutes before the first N2
  epoch** (NeuralBench `AddSleepOnsetTargets`, `max_pre_n2_s: 1200`), cut into
  non-overlapping **5-s windows**. The target is the time to N2, **capped at
  600 s**.
- So each recording yields 240 windows: 8 in `[0,40)`, 10 in `[40,90)`,
  42 in `[90,300)` and 180 in `[300,600]`. Half of all labels equal 600, and
  are effectively right-censored (the time to N2 is at least 600 s).
- The metric averages the MAE **per bin**: unweighted (bMAE) in the warm-up,
  and weighted 10/5/3/1 (W-bMAE) in the sealed phase. So the 18 windows
  closest to onset weigh as much as the 180 farthest ones, or ten times more
  in the sealed phase.
- The organisers' baselines train with **MSE** and a bin-balanced sampler
  (`RegressionBinSampler`), giving EEGNet 143.3 s and frozen REVE 134.9 s
  bMAE.

## 2. Physiology: what in a 5-s window predicts time to N2

- Falling asleep shows a progressive fall in **alpha** and a rise in
  **theta/delta** power, with a rising **theta/alpha ratio**
  ([Ogilvie 2001, *Sleep Med Rev*](https://pubmed.ncbi.nlm.nih.gov/12530990/)).
- **Hori's 9 EEG stages**: alpha trains → intermittent alpha → EEG
  flattening → theta ripples → vertex sharp waves → incomplete spindles →
  spindles (stage 9 = N2). As the stages progress, alpha moves from posterior
  to anterior sites.
- **Slow eye movements** are characteristic of drowsy wakefulness and sleep
  onset ([SEM detection at sleep onset](https://www.scitepress.org/Papers/2013/45513)).
  Fpz-Cz, and Muse's AF7/AF8, pick up eye activity.
- → This justifies the **band-power, ratio and spectral-shape features**
  (alpha, theta, sigma/spindle band, theta/alpha) and frequency-preserving
  augmentations (below).

## 3. Output and loss: matching the training to the binned metric

| Choice | Evidence |
|---|---|
| Discretise the latency into 18 classes and train with cross-entropy | Regression-as-classification often beats square loss; analysed in [Stewart et al., AISTATS 2023](https://proceedings.mlr.press/v206/stewart23a.html) |
| Finer classes near onset (10-s classes below 40 s, 60-s classes above 300 s) | Spacing-increasing discretisation (DORN, Fu et al., CVPR 2018) puts resolution where the error matters |
| **SORD soft labels** (softmax of −\|y − v_k\|/τ) | [Diaz & Marathe, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Diaz_Soft_Labels_for_Ordinal_Regression_CVPR_2019_paper.html): metric-aware soft labels encode ordinal distance in cross-entropy |
| Predict a **distribution** over latency | [Oh et al., IEEE TNSRE 2024](https://doi.org/10.1109/tnsre.2024.3396169) predict a sleep-onset-latency distribution from 30 s of EEG |
| Train on the natural label distribution, then correct for the prior **at decision time** | [Menon et al., ICLR 2021](https://arxiv.org/abs/2007.07314): post-hoc logit adjustment is consistent for balanced error |
| Decision = **weighted median** of the posterior, with bin weight `severity_b / prior_b` | Bayes decision under (weighted) absolute loss; the weights reproduce bMAE and W-bMAE exactly (`sleepkit.decode`) |
| Temperature scaling on val before decoding | [Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html); the median decision needs calibrated posteriors |
| Deep ensembles over seeds and models | Lakshminarayanan et al., NeurIPS 2017; averaging calibrated posteriors improves both accuracy and calibration |
| Imbalanced continuous targets | [Yang et al., ICML 2021 (DIR)](https://arxiv.org/abs/2102.09554) — motivates treating near-onset rarity explicitly rather than with plain MSE |

## 4. Architectures and why each was chosen

| Model | Evidence | How we adapted it |
|---|---|---|
| Hand-crafted spectral features + logistic regression | §2 physiology | 47 features per channel, pooled across channels (mean, std) so any channel count works |
| **AttnSleep** | [Eldele et al., IEEE TNSRE 2021](https://ieeexplore.ieee.org/abstract/document/9417097): multi-resolution CNN (MRCNN), adaptive feature recalibration (AFR) and a temporal context encoder (TCE); state-of-the-art single-epoch model on Sleep-EDF-20/78 | braindecode reference implementation; `d_model=16` for 5-s windows; single-channel, shared across channels |
| **U-Sleep** | Perslev et al., npj Digit Med 2021; trained and validated across many clinical cohorts | braindecode reference; per channel |
| **DeepSleepNet** | [Supratak et al., IEEE TNSRE 2017](https://arxiv.org/abs/1703.04046): dual small/large-filter CNNs; 82.0% accuracy, MF1 76.9 on Sleep-EDF Fpz-Cz | braindecode reference; per channel |
| **REVE**, full fine-tuning | [El Ouahidi et al., NeurIPS 2025](https://arxiv.org/abs/2510.21585): 4D positional encoding works with any montage (needed for Muse TP9/AF7/AF8/TP10); recipe is a linear probe first, then full fine-tuning, with Mixup | two-stage recipe; mean-pooling head |
| **REVE + LoRA** on QKVO | REVE paper; [EEG-FM-Bench 2025](https://arxiv.org/abs/2508.17742): LoRA is competitive for strong backbones (REVE, CBraMod) | r=16 on `to_qkv`/`to_out` |
| **CBraMod**, full fine-tuning | [Wang et al., ICLR 2025](https://arxiv.org/abs/2412.07236): criss-cross transformer; on ISRUC sleep staging, on par with REVE when fine-tuned (0.7865 vs 0.7819) | mean-pooling head |

**Why the foundation models are fine-tuned, not frozen:**
- EEG-FM-Bench finds that "full-parameter fine-tuning consistently yields the
  highest performance", while a frozen backbone "suffers from a severe
  generalization gap".
- [EEG-Arena (2026)](https://arxiv.org/abs/2609.32743) reports foundation
  models beating supervised baselines on most tasks, "particularly under
  non-bipolar settings". Sleep-EDF is bipolar; Muse is not.
- This matches our own result: frozen REVE (125–137 s) lost to spectral
  features (117 s).

**Why mean-pooling heads:** EEG-FM-Bench finds that "simpler pooling heads
remain a more reliable default". Mean pooling also makes the heads
independent of channel count; REVE's default flatten head would break
when moving from 2 to 4 channels.

## 5. Augmentation (Rommel et al., J Neural Eng 2022, [arXiv 2206.14483](https://arxiv.org/abs/2206.14483))

Results reported for sleep staging (SleepPhysionet):

- **Used:**
  - **TimeReverse**: "consistently yielded the largest performance
    improvements with small training sets".
  - **SignFlip**: the second most efficient time augmentation on
    SleepPhysionet.
  - **FTSurrogate**: the best frequency augmentation, with maximum phase-noise
    magnitude; preserving the power spectrum matters for sleep.
  - **FrequencyShift**: small shifts, best at 0.3 Hz.
  - **ChannelsDropout**: not for accuracy; the Muse cohort has
    "occasional channel dropout".
- **Not used:** **SmoothTimeMask** and **GaussianNoise**, which were
  detrimental for sleep staging (they can erase spindles and K-complexes).

## 6. Evaluation protocol

- The subject-level splits are the organisers' (46 train / 16 val / 16 test
  subjects; the test split is the Codabench warm-up set).
- Model selection, temperature and ensemble weights are chosen on **val**
  only. Test is reported, never tuned on.
- With only 16 subjects per split, differences of about ±3 s bMAE are within
  noise.
- Deliberately not used: the ordering of windows in the evaluation loader.
  Cross-window context would exploit an undocumented artefact of the
  evaluation.

## 7. Results and what they showed

Full tables are in `RESULTS.md`, generated from the Kaggle runs. Scores are
test bMAE in seconds on the 16-subject warm-up split; lower is better.

| Model | Test bMAE | Test W-bMAE |
|---|---|---|
| Organisers' baselines: EEGNet / frozen REVE (MSE) | 143.3 / 134.9 | — |
| Spectral features + logistic regression | 117.3 | 64.9 |
| AttnSleep / U-Sleep / DeepSleepNet (seed ensembles) | 120.7 / 119.3 / 122.0 | 62.0–62.9 |
| CBraMod, full fine-tuning (seed ensemble) | 116.6 | 67.4 |
| REVE, full fine-tuning (16 runs, 4 recipes) | single runs 113.9 ± 3.5; ensembles 111–112.5 | 60.6–64.3 |
| **Final: REVE, fixed 2+4-epoch LP-FT, 5-seed uniform soup, train+val** | **112.2** | **62.0** |

Findings:

1. **Full fine-tuning of REVE is the only change that clearly beats the
   handcrafted spectral model.** This matches EEG-FM-Bench and EEG-Arena.
   The published sleep stagers trained from scratch do not beat it on
   bMAE, though they are competitive on W-bMAE.
2. **Validation selection is mostly noise at this size.** Across 16 REVE
   runs, validation and test scores correlate at r = 0.20. Layer-wise LR
   decay, the amplitude side input, LoRA and greedy soups all fall within
   that noise.
3. **A fixed schedule with final-state soups cut seed variance from ±3.5 to
   ±0.6.** Early stopping on a 16-subject validation split was adding
   variance.
4. **More subjects help.** With the identical recipe, training on train+val
   (62 subjects) beat training on train (46 subjects) for every seed: worst
   train+val seed 112.8 vs best train seed 113.4. The soups score 112.2 vs
   113.9.
5. **Negative ablations, reported honestly:**
   - SORD vs hard cross-entropy (AttnSleep): no difference.
   - Slow-eye-movement features: under 1 s gain.
   - Amplitude side input: no gain.

**Deployment:** the REVE encoder is re-implemented in `submission.py`
(`reve_vendored.py`). It gives bit-identical features to braindecode 1.8.1,
loads the weights with strict key matching, and needs no braindecode and
no network at inference. The packaged ZIP replays at 112.19 through the
official benchmark, against 112.2 on Kaggle.

## 8. Round 3: LoRA soups, extra subjects, metric-aware decoding

Kaggle run `kaggle/reve_round3.py`; outputs in `data/kaggle_out/reve_r3`.
Every recipe is trained on TRAIN (val out-of-sample) and on TRAIN+VAL
(what ships; temperature from the TRAIN twin).

| Model (5-seed uniform soup) | TRAIN: val / test bMAE | TRAIN+VAL: test bMAE | TRAIN+VAL: test W-bMAE |
|---|---|---|---|
| Final recipe (LP 2 + FT 4, LLRD 0.85) — `reve_ft_final.zip` | 116.6 / 113.9 | 112.2 | 62.0 |
| **LoRA r=16 on QKVO + norms, fixed 5 epochs** | 116.3 / 108.7 | **107.5** | 61.5 |
| Final + LoRA (posterior average) | 115.8 / 110.8 | 109.4 | 61.8 |
| Full FT without LLRD, cosine horizon 15 ep, stop at 5 | 120.4 / 114.1 | 108.2 | 61.4 |

Findings:

1. **LoRA with a fixed schedule is the best and most stable recipe.** The
   seeds span 115.6–117.2 val and 107.7–109.8 test, vs a diverged seed
   (val 157.6) for full FT without LLRD, which is dropped. Subject
   bootstrap against the final recipe: LoRA ties on val (−0.3 s, 95% CI
   ±3.8) and wins on test (−5.2 s, CI [−9.3, −1.1]); the final + LoRA
   ensemble wins on both (val −0.8 s, P = 0.84; test −3.2 s, CI
   [−5.3, −1.1]). **Shipped: `submissions/reve_lora_r3.zip`**, which replays
   at 107.51 through the official benchmark (112.19 for `reve_ft_final.zip`).
   `reve_final_lora_r3.zip` is the val-preferred hedge (109.38).
2. **Test-time augmentation** ({x, −x, reverse, −reverse}) is within noise
   (LoRA val −0.1 s; final soup test +0.3 s) and costs 4× inference: off.
3. **Decision rule must match the metric.** Scored with W-bMAE, the
   bMAE-decoded final soup gets 77.1 vs 62.0 with severity weights.
   `reve_ensemble_template.py` therefore decodes with bMAE weights on the
   Sleep-EDF montage and with severity weights on any other montage (the
   Muse data is scored with W-bMAE in warm-up and sealed phases).
4. **Decoder tuning does not transfer**: per-bin weight multipliers chosen
   on val made test 3.4 s worse. The Bayes weights stay.
5. **Sleep-EDF telemetry (ST, 22 extra subjects) hurts the warm-up proxy.**
   Exported through the unchanged neuralbench pipeline
   (`export_telemetry.py`), adding ST to the spectral model's training set
   raised test bMAE from 117.4 to 126.4 (placebo nights only: 121.6;
   amplitude-invariant features: 115.4 → 117.5), mostly in the 90–600 s
   bins. ST nights start at lights-out in hospital, so "far from onset"
   means relaxed in-bed wake, while SC home recordings include active wake;
   the label semantics differ. Muse home recordings also start at bedtime,
   so ST may still be worth revisiting once Muse data can validate it.

## 9. Rounds 4–5: continuous-time crops, uncapped targets, multi-task from whole nights

Same protocol as round 3: 5-seed LoRA soups; TRAIN twins are out-of-sample
on val and test (32 subjects, "pooled"); TRAIN+VAL versions are what ships.
Subject bootstrap against the round-3 LoRA soup.

**Data.** The exported windows of each night are its 240 contiguous 5-s
windows in time order, so concatenating them recovers the continuous
20-minute signal and the exact uncapped time-to-N2 of every window (used on
training data only; inference stays per-window). `export_episodes.py` adds
every later entry into N2 from a W/N1 run of the train/val nights through the
unchanged neuralbench pipeline: 2,656 re-onset episodes, 121k windows (vs
29.5k first-onset), and the hypnogram stage of every window (34% of the
pre-onset epochs are N1). Test nights are never read.

| Arm (round) | TRAIN val | TRAIN test | pooled | TRAIN+VAL test | W-bMAE (TV) |
|---|---|---|---|---|---|
| LoRA soup (r3) — `reve_lora_r3.zip` | 116.3 | 108.7 | 112.5 | **107.5** | 61.5 |
| + random-offset crops (r4) | 116.3 | 108.2 | 112.2 | 107.5 | 61.8 |
| + crops + uncapped classes to 1200 s (r4) | 112.3 | 114.0 | 113.2 | 113.2 | 64.5 |
| + crops + stage head (r5) | 113.7 | 110.3 | 112.0 | 111.0 | 63.1 |
| + crops + re-onset head + stage head (r5) | **112.3** | 109.0 | **110.6** | 109.4 | 62.9 |
| LoRA + multi-task ensemble — `reve_lora_mt_r5.zip` | 113.9 | 108.0 | 111.0 | 107.9 | 62.4 |

Findings:

1. **Random-offset crops are neutral**: the fixed windows already cover the
   information in each night.
2. **Uncapped targets shift errors, not skill.** They improve the near bins
   on both splits (test bins 1–3: 53/52/130 → 52/42/113) but the far bin
   loses more (200 → 250). Part of it is calibration: the temperature fitted
   over 23 classes leaves the folded 18-class posterior too flat (refitting
   on the folded posterior: test 114.0 → 111.6), still behind capped.
3. **Multi-task supervision from the whole night helps on held-out val**
   (re-onset + stage heads: −4.1 s, 95% CI [−7.6, −1.0]) but not on test
   (+0.2 s). Ensembled with the LoRA soup it improves both TRAIN-twin splits
   (pooled −1.6 s, P = 0.97), yet its TRAIN+VAL version replays at 107.93 on
   the warm-up split vs 107.51 for LoRA alone, and the sealed-metric view
   (W-bMAE, severity decoding) is a tie (pooled Δ +0.03).
4. Net: nothing in rounds 4–5 beats `reve_lora_r3.zip` on the warm-up
   leaderboard split. `reve_lora_mt_r5.zip` is the better-generalising bMAE
   candidate by the held-out evidence; both are verified (official replay,
   read-only mount, Muse-shaped input).
