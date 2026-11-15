# External sleep datasets for pretraining (survey, 2026-10-21)

Rule 4 of the terms allows pretraining on public, redistributable datasets. The FAQ also allows NSRR datasets under an active licence. Every corpus used has to be declared in the final method description, with a compute estimate.

## What Muse records

Muse has four dry electrodes, TP9, AF7, AF8 and TP10, referenced to Fpz.

- **TP9/TP10 − Fpz.** These are long derivations from behind the ear to the forehead. They carry most of our signal: theta and sigma (spindles) build up toward N2, and frontal alpha changes.
- **AF7/AF8 − Fpz.** These are short frontal derivations, dominated by eye movements. The slow-eye-movement band falls as onset approaches.

A useful external dataset either uses the same kind of hardware (dry electrodes, forehead or behind the ear, at home), or has PSG channels from which Muse-like derivations can be rebuilt. The rebuilt derivations are frontal channels against a mastoid reference, standing in for TP9/TP10, and EOG channels, standing in for AF7/AF8.

Two things make the data useful for our target:

- **Number of onsets.** Each night gives one first-N2 onset from lights-off. Awakenings during the night followed by a return to N2 give extra "re-onset" episodes, many per night.
- **Several nights per person.** The sealed score includes new nights from people already in the training data, so repeat nights help the model learn that structure.

## Ranked shortlist

| # | Dataset | Licence | Size | Nights / people | Channels relevant to Muse | Why |
|---|---|---|---|---|---|---|
| 1 | **BOAS**, OpenNeuro ds005555 | CC0 | 36 GB | 128 / 100 | Dry wearable headband at **AF7, AF8**, simultaneous with PSG (F3, F4, C3, C4, O1, O2, EOG, EMG); stages are a 3-scorer consensus | Closest hardware match there is: a dry forehead wearable at the same frontal sites as Muse, labelled by PSG. It teaches device-domain features, and the PSG gives frontal–mastoid derivations similar to TP–Fpz. The recording setting (lab or home) isn't stated. |
| 2 | **HMC**, PhysioNet hmc-sleep-staging 1.1 | CC-BY 4.0 | 13 GB zip | about 148 / about 148 | F4-M1, C3-M2, C4-M1, O2-M1, E1-M2, E2-M2 | Recordings are clipped to lights-off, which gives clean onset-latency targets. Mastoid-referenced frontal and EOG channels are close to the Muse derivations. It is a clinical population. |
| 3 | **Sleep-EDF Expanded**, sleep-cassette part | ODC-By 1.0 | 8 GB | 153 / 78 | Fpz-Cz, Pz-Oz, horizontal EOG | Recorded at home, two nights per person (useful for the seen-sleeper structure), and cheap to get. Fpz is the Muse reference. Older adults. |
| 4 | **Ear-EEG EESM17** (ds004348), **EESM23** (ds005178) | CC0 | 8.8 GB / 27.6 GB | 9 nights; 10 people × 12 nights | 12–14 ear-EEG electrodes, which are spatially close to TP9/TP10, plus partial PSG | Self-applied at home, many nights per person. Only the PSG nights of EESM23 (2 per person) have stage scoring. Small. |
| 5 | **PhysioNet/CinC 2018** | ODC-By 1.0 | 135 GB (training half) | 994 labelled / 994 | F3-M2, F4-M1, C3-M2, C4-M1, O1-M2, O2-M1, E1-M2 | The volume option: about 8× our onset count. Lab, clinical (arousal study). Use it if stage 1 shows that pretraining pays. |
| 6 | **NSRR**: MESA, CFS, SHHS, WSC | Data use agreement | Hundreds of GB | Thousands | Mostly C3/C4-M; MESA also has Fz-Cz and Cz-Oz | Huge, but access takes days to weeks, and the redistribution status sits awkwardly with Rule 4 (the FAQ allows it). WSC has multiple-sleep-latency-test naps, many onsets per person. |

Considered and set aside:

- **EESM19** (ds005185). CC0, 80 nights of PSG plus ear-EEG, but 287 GB.
- **Dreem DOD-H/O.** 80 nights, licence unclear, and sources disagree on the channels.
- **Surrey cEEGrid** (ds005207). cEEGrid and PSG weren't aligned when recorded; only a post-hoc alignment exists.
- **MindBigData.** It is Muse hardware, but contains no sleep.
- **The 64-channel nap set** (22 people). Too small.
- **MASS.** Registration and an ethics process.
- **CAP.** A pathology database.

## Recommended first batch

BOAS + HMC + Sleep-EDF SC: about 57 GB, about 430 nights, all with permissive licences. Downloading and extracting features on Kaggle with internet enabled, one recording at a time, keeps it off the local disk. OpenNeuro is also mirrored on public S3 at `s3://openneuro.org/ds005555`.

How to use it, cheapest first:

1. **Map external channels into the Muse slots.** Frontal-mastoid derivations go into the TP9/TP10 slots and EOG or headband channels into AF7/AF8. Slots with nothing to fill are marked dead; the GRU already handles dead channels. Then compute the same 210 features.
2. **Pretrain the GRU** on time to first N2 from lights-off, plus re-onset episodes, with a flag for the dataset or episode type. Fine-tune on Muse.
3. **Fine-tune REVE** on Wake/N1/N2 using the real electrode positions. REVE is position-aware, so mixed montages need no remapping. Re-stack it into the GRU.

**Gate:** the participant-fold score (unseen proxy) must improve, with a paired-bootstrap CI that excludes 0 (`muse/sealed_score.py`).
