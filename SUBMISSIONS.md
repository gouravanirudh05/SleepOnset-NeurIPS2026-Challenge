# Sealed final phase: submission plan

**The sealed phase closes on Nov 21 at 23:59 CET.** Scores from the warm-up phase don't
count. Every build has to be uploaded again to the **Sealed Final Phase**, under **My
Submissions** on Codabench.

## Rules that shape the plan

- **Limit:** 7 uploads per team, at most 1 per day. The quota is shared by all team members.
- **What counts as an upload:** any ZIP that is queued, running or finished, including a
  re-upload of the same model. A `Failed` upload does not count. Deleting an upload does not
  give back its slot.
- **Ranking:** Codabench keeps the **best** sealed score (`Force_Best`). Weaker builds cost
  nothing except a slot, so we spend slots on builds that could win under a *different*
  assumption about the private data.
- **No feedback:** sealed logs, predictions and scoring output are hidden, so check every ZIP
  locally first. Each run is limited to 60 minutes on one A100.
- **Check first:** look at My Submissions to see how many slots the team has already used.

## Upload order

Every ZIP is attached to the GitHub release
[`sealed-submissions`](../../releases/tag/sealed-submissions).

| Day | ZIP | Public LB | Sealed-style CV (unseen / seen / mean) | Why |
|---|---|---|---|---|
| 1 | `muse_reve_tv.zip` | **37.17** | 37.30 / 36.21 / 36.76 | Best public score, proven on Codabench. It puts a strong score on the board first. |
| 2 | `muse_r5_tv.zip` | 37.60 (offline) | **37.06 / 36.06 / 36.56** | Best on the sealed-style score, on both halves. Round 6 chose it as the final base. It has never run on Codabench. |
| 3 | `muse_lattice_tv.zip` | 37.84 | (OOF 36.88) | Uses no REVE. Insures against REVE transferring poorly to new participants or headsets. |
| 4 | `muse_ens5_tv.zip` | 40.50 | (OOF 39.56) | Uses neither the 30-s grid phase nor the trim gate. Insures against the private data being scored or curated differently from the public release. |
| 5–7 | spare | | | Re-upload a failed build, or `muse_class_trim_tv.zip` (37.52; mostly overlaps day 3). |

**Sealed-style CV** comes from `muse/sealed_score.py`. It averages participant-grouped OOF
("unseen") and record-grouped OOF ("seen") 50/50, which is how the sealed score averages its
two groups. See [`muse/ROUND6.md`](muse/ROUND6.md), step 1. The public LB had only 40
recordings, all from seen participants. Its paired noise is about ±1.5, so trust the
sealed-style column over it.

**Not worth a slot:**

- `muse_gru_tv.zip`: superseded by `muse_ens5_tv`.
- The `stack0` variant: tested negative.
- Every Sleep-EDF-era ZIP: these score 60 or worse on Muse, or break on 4-channel input.

**Possible later build:** the r5 ensemble plus one `BIGJOINT_lat_reve` member (a larger GRU
trained jointly with the external sleep data). On the unseen half it scored −0.49, 95% CI
[−0.97, −0.13]. However:

- it was the best of six combinations tried;
- the replicate and seen-half runs (Kaggle `r6bj1` / `r6bj2`) were never downloaded.

Use a spare slot on it only if those runs confirm the gain.

## Checks done

- `muse_reve_tv.zip`: the official benchopt replay reproduces 37.17.
- `muse_r5_tv.zip`: test stream 37.60 offline. On 2026-11-15 the ZIP was extracted and loaded
  with the Muse `meta` (TP9/AF7/AF8/TP10, 128 Hz), and two synthetic recordings were streamed
  through it. Predictions stayed in [0, 600] and `reset_state()` worked; this took 0.12 s
  per window on CPU.
- **Still to do:** replay `muse_r5_tv.zip` with the official benchopt runner on the latest
  official code. Also check what the "Nov 10 / Nov 13 technical updates" in the Terms
  changed.

## Other deliverables for the final phase

- **Method description:** ships with the final submission. It must declare every external
  corpus and give a compute estimate.
  - The shipped builds (`muse_reve_tv`, `muse_r5_tv`, `muse_lattice_tv`, `muse_ens5_tv`) use
    only the public Muse data, plus the public REVE-base checkpoint for the REVE builds.
  - BOAS, HMC and Sleep-EDF were used only in experiments that were not shipped.
- **Reproducibility audit:** Nov 22–30, top 3 teams only. Organisers rerun training from the
  committed configuration, and the rerun score must fall within ±2σ of the submitted score.
  - Recipes: `muse/train_final.py` with `muse/final_groups_*.json`, `muse/package_v4.py`
    (REVE builds) or `muse/package_cells.py`.
  - Trim gate: `muse/extract_trim_gate.py`.
  - REVE stacking: `kaggle/muse_reve_stack.py`.
  - Setup and full method notes: `OVERVIEW.md`.
  - **Gap:** no committed JSON yet describes the exact 9 groups of `muse_reve_tv` /
    `muse_r5_tv`. Their configs are stored inside each `muse_v4.pt` and can be extracted.
- **Timeline:** winners are notified around Dec 1; the workshop is Dec 11–12.
