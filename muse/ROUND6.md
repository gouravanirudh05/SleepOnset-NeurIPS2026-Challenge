# Round 6: data analysis, robustness and the round-5 build (2026-10-21)

All scores are W-bMAE in seconds; lower is better. OOF means participant-grouped 5-fold
out-of-fold over the 500 train+val recordings (2 seeds per config). "Test" means the 40
warm-up leaderboard recordings, whose standard error is about 2.4.

## TL;DR

- **The current best submission is still `muse_reve_tv.zip` (37.17).** I verified it
  locally: an offline stream gives 37.167.
- **The data analysis found the model's signal is real physiology, not curation.** A
  predictor with no EEG beyond the first window scores 58–60. All the gain to 37 comes from
  EEG; the grid and trim tricks add about 2–3 points on top of it.
- **All three robustness and decoding ideas were negative**, each with a paired participant
  bootstrap:
  - mid-recording channel dropout;
  - hiding REVE while a channel is dead;
  - countdown fusion.

  The existing models already degrade gracefully: about +2 for a mid-recording electrode
  loss, and +4 for a whole recording.
- **The round-5 recipe, trained and packaged (`data/replay/muse_r5_tv`), doesn't beat the
  shipped build.** It scores 37.60 on test clean, against 37.17. Under TP10 loss the two are
  identical (39.03 vs 39.04).
- **My CV runs 1–2 points worse than Gourav's README for every config, plain ones included.**
  The code paths are unchanged, so the cause is environment, data or seeds (see
  "Reproducibility").
- **The seen/unseen gap for the GRU is +0.8 OOF.** External-data pretraining is the main
  untried lever aimed at the unseen half of the final metric.

## 1. Data analysis (statistical tests)

**Labels and curation:**

- **Onset times:** median 11.5 min (range 1–25 min).
- **Hazard rises steadily with time in bed**, from 0.4% to over 50% per 2 min. No onset is
  later than 25 min, so the dataset is selected on the outcome. The late hazard partly
  reflects that curation, not physiology.
- **The 30-s grid** holds for 463 of 540 recordings. The test split has more off-grid
  recordings (22.5% vs 13.6%).
- **Off-grid onsets are uniform mod 30 s** (Rayleigh p = 0.22). There is no hidden shifted
  grid to recover. Their onsets also carry fractional-second offsets of 0–5 s.
- **Trimming clusters by participant** (χ² p = 5×10⁻⁵). 12 participants have only trimmed
  recordings.
- **Latency is a moderate personal trait:** ICC 0.39 (ANOVA p = 10⁻¹⁷); leave-one-night-out
  r = 0.46. It is barely usable as a prior: on the test nights, a person's training median
  gives MAE 317 s against 328 s for the global median.
- **Null results:** no first-night effect (p = 0.53). The quality flags and mains frequency
  (50 vs 60 Hz) are unrelated to latency.

**Physiology**, at matched elapsed time and with onset-aligned trajectories:

- **EEG carries information beyond elapsed time.** At 6–8 min elapsed, 65–67 of 210 features
  are FDR-significant, but each one is weak (|ρ| ≤ 0.32).
- **The approach to N2 looks like textbook sleep onset.** Relative to 10 min before onset:
  - theta rises (+0.64 SD);
  - sigma (spindle band) rises (+0.56 SD);
  - frontal alpha rises (+0.43 SD), while temporal alpha rises, then falls back (anterior
    shift of alpha);
  - the slow-eye-movement band (AF7−AF8, 0.3–1 Hz) falls (−0.40 SD).
- **The information horizon is about 5 min.** Changes are significant from 300 s before
  onset.

**Representation**, using boosted trees as a comparative proxy:

- **Raw features mostly encode the person.** Participant identity explains about 14% of
  feature variance, against 2.6% for time-to-onset.
- **Temporal context is the biggest lever.** Adding moving averages and deviation inputs
  takes the proxy score from 112.7 to 86.4 on unseen people.
- **Deviation-from-own-baseline features shrink the seen/unseen gap** from 8.0 to 2.9 in
  the proxy. Raw features still help both groups.
- **TP9 and TP10 carry the signal.** Temporal-only (102.2) is as good as all channels
  (101.5); frontal-only is 137.6.

**Error analysis of the 37.17 build on test:**

| Bin | Share of score | Signed bias |
|---|---|---|
| 0–40 s | 11% | small |
| 40–90 s | 26% | small |
| 90–300 s | **40%** | −59 s |
| 300–600 s | 23% | −203 s |

- The large far-bin bias is the Bayes decoder deliberately shading towards onset, because
  near-onset errors weigh more.
- **Predictions rise in 30% of steps**, even though the true remaining time always falls.
- **The posterior is overconfident** (its 80% intervals cover 72–85%).

**Structure alone, without EEG:** a survival prior, the 30-s grid and the trim gate together
score **58.3–60.3**, against 60.7 for a constant prediction.

## 2. Robustness to channel loss

**Stream tests on test** (change from each build's clean score):

| Failure | Lattice build (37.84) | REVE build (37.17) | REVE build, REVE hidden while dead |
|---|---|---|---|
| TP10 dead throughout | +4.5 | +4.0 | +5.8 |
| TP10 dead from mid | +2.2 | +1.9 | +3.9 |
| TP9 dead from mid | +1.5 | +1.8 | +2.8 |
| AF7 dead throughout | +0.5 | +1.2 | — |

- REVE, trained with `ChannelsDropout`, stays informative when a channel is flat.
- Hiding its output while a channel is dead hurts.

**CV**, arm B (mid-recording channel loss, `p_mid` 0.5, plus REVE hidden over the lost span)
against arm A (round-5 recipe). The comparison uses 4-group ensembles with the soft trim gate,
and a paired participant bootstrap:

| Scenario | Arm A | Arm B | B − A (95% CI) |
|---|---|---|---|
| Clean | 36.95 | 37.26 | +0.31 [+0.06, +0.56] |
| TP10 dead throughout | 38.36 | 38.75 | +0.39 [+0.10, +0.67] |
| TP10 dead from mid | 38.73 | 39.04 | +0.31 [+0.02, +0.61] |
| TP9 dead from mid | 37.92 | 38.16 | +0.24 [−0.17, +0.63] |
| REVE hidden on loss (either arm) | +2.3 to +3.0 worse | | |

**Countdown fusion** blends each window's posterior with the previous window's posterior
shifted by 5 s. It is worse at every strength (arm A: β = 0.1 gives 37.20, β = 0.5 gives
39.18, against 37.04 at β = 0). The GRU already integrates over time, and fusion compounds
its overconfidence.

## 3. The round-5 build (`data/replay/muse_r5_tv`, not uploaded)

**What it is:**

- the 9 groups of the shipped build, trained with Gourav's round-5 recipe (`stack_drop` 0.5,
  `p_drop` 0.3 on the 6 REVE groups);
- trained on all 500 recordings, 4 seeds each, with a REVE rerun on Kaggle (`subhashh`);
- **the REVE rerun reproduces his REVE:** OOF NLL 2.768 vs his 2.771. On test, its NLL is
  2.873 against 2.876 for the shipped REVE, and the two models' predictions correlate at
  0.974.
- **the packaged LoRA merge was checked:** mean |Δ log-prob| 0.0017.

**Scores:**

| | Shipped `muse_reve_tv` | New `muse_r5_tv` |
|---|---|---|
| Test, clean | **37.17** | 37.60 |
| Test, TP10 dead from mid | 39.04 | 39.03 |
| OOF, 8 of the 9 groups (my environment) | — | 37.04 |

- **Adding the two plain groups (post-N2 class, 2-layer) hurts the OOF ensemble here:** 4
  groups give 36.95, 8 groups give 37.04. Their single-group OOF is 41.1 and 42.1, against
  38.8 and 40.6 in the README.
- **Verdict: no evidence the new build is better.** Keep `muse_reve_tv.zip`.

## 4. Reproducibility

Every config is 1–2 points worse in my CV than in the README:

| Config | Mine | README |
|---|---|---|
| Round-4 cls+REVE | 39.86 | 38.67 |
| + `stack_drop` 0.5 | 38.74 | 37.87 |
| + `p_drop` 0.3 | 38.91 | 37.29 |
| Plain lattice | 39.40 | 38.4–38.7 |
| Plain post-N2 class | 41.09 | 38.76 |
| Plain 2-layer | 42.06 | 40.57 |

- Relative effects reproduce: `stack_drop` helps by 1.1 here against 0.8 in his runs.
- Commit 29fadfe changed no defaults on the plain code path.
- **The same plain lattice config run locally gives 38.74 OOF**, inside the README's
  38.4–38.7 range, against 39.40 on Kaggle. Code, data and seeds are identical. So about 0.7
  of the gap is the run environment: Kaggle's torch build and CPU numerics send the chaotic
  GRU training down a different path. That is about the size of the seed-to-seed noise the
  README itself quotes (0.5).
- **The plain post-N2 and 2-layer gaps (+1.5 to +2.3) are larger** and are not explained
  yet; they need local reruns.
- **Consequences:**
  - comparisons within one environment (arm A vs B) are valid;
  - absolute OOF numbers shouldn't be compared across setups;
  - the Kaggle-trained round-5 groups may be slightly weaker than locally trained ones,
    which fits 37.60 vs 37.17 (within the noise of 40 recordings).
- **Ask Gourav** for his `cv_results.jsonl` and torch version. Train final models in the
  environment the CV was selected in.

## 5. Recommended next steps

1. **External-data pretraining for unseen-participant transfer** (HMC, PhysioNet 2018, NSRR;
   allowed if declared). Use their full hypnograms to build many sleep-onset episodes, as
   auxiliary training for the REVE window model. This is the main untried lever aimed at the
   unseen half of the final metric (gap +0.8). It is the costliest, because of the montage
   mismatch (mastoid and forehead sites vs PSG) and the hospital/home shift.
2. **Person-invariant inputs** (deviation from the recording's own baseline) as extra
   ensemble members, judged on participant-fold OOF only. They shrink the identity
   dependence the proxy found.
3. **Not worth it:**
   - more channel-dropout schemes;
   - countdown fusion;
   - grid-phase estimation (no recoverable structure);
   - the trim log-odds variants (small, and tied to a curation quirk).

## Files

| What | Where |
|---|---|
| CV outputs, full analysis log | `data/muse_runs/r6/` (`analysis_full.txt`) |
| Round-5 final groups | `data/muse_runs/r6/r6{x,y,z,w}/out/` |
| Packaged build | `data/replay/muse_r5_tv/` |
| REVE rerun | `data/kaggle_out/muse_reve_subhashh/` |
| Kaggle (private, `subhashh`) | datasets `sleep-onset-muse-windows`, `sleep-onset-muse-code`; kernels `sleep-onset-muse-reve`, `sleep-onset-muse-r6{a..h,w..z}` |

**Code added:**

- `cv_gru.py`: `SLEEP_STRESS=1` channel-loss evaluation.
- `train_gru.py`: `p_mid` and `stack_on_loss` options.
- `submission_v4_template.py` and `package_v4.py`: the `--stack-off-dead` option.
- `extract_v4.py`, `r6_analyse.py`, `kaggle/muse_r6_cv.py`, `kaggle/make_r6_kernels.py`.

All defaults are unchanged, so old configs and checkpoints reproduce.

## Boundary heads (`aux_bins`), kernels r6i / r6j: negative

Four sigmoid heads ("remaining < 40 / 90 / 300 / 600 s") train next to the main head, with weight 0.5 or 1. Full output: `data/muse_runs/r6/aux_analysis.txt`; script: `muse/aux_analyse.py`.

- **Multi-task effect on the main head:** none. Paired participant-bootstrap deltas run from −0.15 to +0.08, and every 95% CI spans 0 (for example AUX1_lat_reve −0.15 [−0.54, +0.25]).
- **Bin discrimination:** the heads are slightly *worse* than the bin probabilities implied by the main posterior (<90 s: 0.944 vs 0.946–0.947; <300 s: 0.850–0.855 vs 0.850–0.857).
- **Decode-time fusion:** best is alpha 0.25 at −0.04 OOF, which is noise; on test it is +0.13. At alpha 1, fusion improves the 90–300 MAE (86→80) but blows up the 300–600 bin (228→292), a net +1.9.
- **Conclusion:** the main head already extracts all the bin information the features carry. The bin-oracle gap is missing information, not a modelling or loss-shaping problem. Gains now have to come from new information: external pretraining, better representations, or more data.
- **Public-test noise:** 40 recordings, all from seen participants. Absolute 95% CI is about ±5; paired config-vs-config CI is about ±1.5. Public LB differences under about 1 point are not evidence.

## Step 1: sealed-style selection score (`muse/sealed_score.py`, kernels r6k–r6r)

The local stand-in for the sealed score has two halves:

- **unseen:** participant-grouped 5-fold OOF;
- **seen:** record-grouped 5-fold OOF.

The two halves are macro-averaged. Every build gets the soft trim gate, and pairs of builds are compared with a paired participant bootstrap that resamples both halves together. All runs are on Kaggle. Output: `data/muse_runs/r6/sealed_step1.txt`.

| build | unseen | seen | macro |
|---|---|---|---|
| reve_tv (public LB 37.17) | 37.30 | 36.21 | 36.76 |
| r5 (public LB 37.60) | **37.06** | **36.06** | **36.56** |
| both (union) | 37.13 | 36.13 | 36.63 |

Paired macro deltas:

- reve_tv − r5: +0.19 [−0.04, +0.44]
- reve_tv − both: +0.13 [+0.02, +0.25]
- r5 − both: −0.07 [−0.20, +0.07]

**Decision:** carry the **r5** recipe (stack_drop 0.5, p_drop 0.3) forward as the final base. It is at least as good on both halves. The public LB ordering (reve_tv ahead by 0.43) is within public-test noise (paired CI about ±1.5) and points the wrong way.

Other observations:

- The seen–unseen gap is about 1.0 for every build.
- The trim gate is worth about 1.0 macro (36.56 vs 37.52 without it).

## External pretraining, round 1 (kernels r6s, r6t, r6u): negative

Data: BOAS + HMC + Sleep-EDF SC, exported with `muse/export_external.py`. That gives 1361 episodes (375 night onsets, 986 re-onsets) from 324 people, uploaded as the private Kaggle dataset `subhashh/sleep-onset-external`. Configuration is the `pretrain` block of `cv_gru.py`, on the round-5 recipe. Comparisons use paired participant-bootstrap OOF (`muse/pair_compare.py`).

| variant | OOF | baseline | delta [95% CI] | public test |
|---|---|---|---|---|
| PRE_cls_reve (pretrain → fine-tune) | 40.81 | A_cls_reve 38.84 | +1.97 [+0.07, +4.71] | 40.61 vs 39.75 |
| PREft_cls_reve (fine-tune lr 1e-3) | 39.34 | 38.84 | +0.50 [−0.52, +1.60] | 42.67 |
| PREnight_cls_reve (night onsets only) | 41.15 | 38.84 | +2.31 [+0.75, +4.51] | 39.79 |
| JOINT_cls_reve (external data in every fold) | 38.51 | 38.84 | −0.33 [−1.85, +1.03] | 43.55 |
| PRE_lat_reve | 38.79 | A_lat_reve 38.91 | −0.12 [−1.85, +1.66] | 41.53 vs 40.86 |
| PRE_lat (no REVE) | 41.03 | A_lat 39.40 | +1.63 [+0.35, +3.21] | 42.41 vs 41.25 |

**Diagnosis:**

- Pretraining on time to N2 transfers the external timing prior. The external night onsets run long: median 14–24 min against Muse 11.5 min, which is capped at 25.
- That prior survives fine-tuning:
  - the 300–600 s bias improves (−243 → −203);
  - the high-weight 0–40 / 40–90 s bins get worse (+2 / +4 s MAE);
  - a few recordings blow up, so the CIs are wide.

**Next:** timing-free pretraining (`"target": "near"`), kernels r6v / r6va:

- train only "N2 within 30 / 60 / 90 / 150 / 300 s" heads;
- jitter elapsed time by 0–200 windows;
- keep the encoder and fit a fresh head on Muse.

## External pretraining, round 2 (timing-free "near" target, kernels r6v / r6va): negative

| variant | OOF | baseline | delta [95% CI] | public test |
|---|---|---|---|---|
| NEAR_cls_reve | 39.47 | A_cls_reve 38.84 | +0.63 [−0.28, +1.50] | 40.46 vs 39.75 |
| NEARft_cls_reve (fine-tune lr 1e-3) | 40.09 | 38.84 | +1.25 [+0.18, +2.29] | 42.59 |
| NEAR_lat_reve | 38.45 | A_lat_reve 38.91 | −0.46 [−2.22, +0.86] | 41.18 vs 40.86 |
| NEAR_lat | 39.99 | A_lat 39.40 | +0.58 [−0.64, +1.78] | 42.12 vs 41.25 |

Diagnostics, single-window linear models on the same features, participant folds:

| N2 within | Muse → Muse | external → Muse | Muse + external → Muse (external weight 0 / 0.25 / 1) |
|---|---|---|---|
| 90 s | 0.841 | 0.758 | 0.841 / 0.838 / 0.834 |
| 300 s | 0.725 | 0.671 | 0.725 / 0.727 / 0.724 |

Transfer from external data alone, by dataset: HMC 0.781, Sleep-EDF 0.755, BOAS 0.669.

**Conclusion:**

- The external data carries a real but weaker version of the same mapping.
- With about 70k Muse windows, the mapping from the 210 hand-made features to the target is not limited by sample size. Adding external examples cannot add information at this level.
- Feature-level pretraining is closed.
- The only remaining external-data lever is representation learning on raw signals: fine-tune REVE on external stages with the real electrode positions, then re-stack.

## Bigger GRUs, with and without external data (kernels r6bg1–r6bg4)

Configuration: BIG = round-5 recipe with hidden 256, embedding 192, dropout 0.4. Output: `data/muse_runs/r6/big_compare.txt`.

| comparison | delta [95% CI] | public test |
|---|---|---|
| BIG_cls_reve vs A_cls_reve | +0.20 [−0.95, +1.22] | 38.70 vs 39.75 |
| BIGNEAR_cls_reve vs BIG_cls_reve | +0.99 [+0.01, +2.01] | 40.19 |
| BIG_lat_reve vs A_lat_reve | −0.03 [−0.76, +1.02] | 39.77 vs 40.86 |
| BIGNEAR_lat_reve vs BIG_lat_reve | −0.33 [−1.87, +1.06] | 40.38 |
| BIGJOINT_lat_reve vs A_lat_reve | −0.51 [−2.59, +1.15] | 41.16 |
| BIG2_lat_reve (2 layers) vs A_lat_reve | −0.39 [−1.27, +0.46] | 39.73 |
| BIG2NEAR_lat_reve vs BIG2_lat_reve | +0.37 [−1.00, +1.63] | 40.62 |

**As single models:** size alone is neutral, and pretraining a big model doesn't help.

**As members added to the r5 ensemble** (unseen half, trim gate, paired bootstrap):

| added member | delta [95% CI] |
|---|---|
| BIG_lat_reve (no external data) | −0.03 [−0.10, +0.05] |
| BIG2_lat_reve | −0.09 [−0.21, +0.02] |
| NEAR_lat_reve | −0.23 [−0.59, +0.01] |
| **BIGJOINT_lat_reve** | **−0.49 [−0.97, −0.13]** |
| BIG2 + BIGJOINT + NEAR_lat + BIGNEAR_lat | −0.53 [−1.03, −0.15] |

Public test of the fold-averaged ensemble: r5 38.38, with BIGJOINT 38.26.

**Reading:** the joint-trained member adds diversity, not single-model accuracy. The no-external twin (BIG_lat_reve) adds nothing, so the gain comes from the external data.

**Pending:**

- r6bj1: the seen half (record folds);
- r6bj2: a seed 2–3 replicate.

Six combinations were tried and the best one picked, so the replicate is the guard against a winner's curse.
