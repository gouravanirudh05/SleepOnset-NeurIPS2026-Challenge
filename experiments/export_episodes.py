"""Export every pre-N2 episode of the train/val nights for multi-task training.

The competition windows cover only the 20 minutes before each night's
*first* N2 epoch (240 windows per night). The same nights hold many more
entries into N2 from a run of wake/N1 epochs: after nocturnal awakenings and
N1 periods (~3400 episodes over the 153 Sleep-EDF nights, ~150k 5-s windows,
20x more windows within 90 s of an N2 entry than first onsets provide).

``AddSleepEpisodes`` replaces the competition's ``AddSleepOnsetTargets`` in
the unchanged neuralbench ``eeg/sleep_onset`` pipeline (same filtering,
resampling and scaling). It emits the competition's first-onset marker
(episode 0) plus one marker per later N2 entry (episode k >= 1) spanning the
contiguous W/N1 run before it (at most ``max_pre_n2_s``). Windows tile each
marker with the usual 5-s stride; the target extractor gives each window its
time to *that* episode's N2 entry (cap raised to 1200 s, i.e. uncapped).

Only train and val subjects are exported; test-split nights are never read.
Writes ``episodes.npz``:

- ``sig`` (C, S) float16: re-onset episodes (k >= 1), concatenated;
- ``ep_*``: per episode start offset / length (samples), split (0 train,
  1 val), subject, episode index;
- ``stage`` int8 per 5-s slot of every episode (W 0, N1 1, REM 2, -1 other),
  with ``ep_stage_off`` offsets;
- ``first_stage_{train,val}`` int8 (n_windows,): hypnogram stage of every
  window of ``train.npz`` / ``val.npz`` (matched by exact signal equality).

    python experiments/export_episodes.py --data <BENCHOPT_DATA_HOME>/neural_compet \
        --arrays <arrays> --out <arrays>/episodes.npz
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_utils.data import to_numpy  # noqa: E402
from benchmark_utils.nb_task import _quiet_neuro_logs, _task_data_config  # noqa: E402
from neuralbench.transforms import AddSleepOnsetTargets  # noqa: E402

EPOCH_S = 30.0
STAGE_CODE = {"W": 0, "N1": 1, "R": 2}


def stage_epochs(evs):
    """Scored 30-s epochs of one timeline -> (start times, stage labels)."""
    st = evs[evs.type == "SleepStage"].sort_values("start")
    t, s = [], []
    for start, dur, stage in zip(st.start, st.duration, st.stage):
        n = int(round(dur / EPOCH_S))
        t += list(start + EPOCH_S * np.arange(n))
        s += [stage] * n
    return np.asarray(t, float), np.asarray(s, object)


class AddSleepEpisodes(AddSleepOnsetTargets):
    """First-onset marker (episode 0) + one marker per later N2 entry that
    follows a contiguous run of W/N1 epochs (episode k >= 1)."""

    def _emit_for_timeline(self, evs: pd.DataFrame) -> pd.DataFrame:
        first = super()._emit_for_timeline(evs)
        if first.empty:
            return first
        first["episode"] = 0
        rows = [first]
        t, s = stage_epochs(evs)
        eeg = evs[evs.type == "Eeg"]
        rec_start, rec_stop = float(eeg["start"].min()), float(eeg["stop"].max())
        t_first = float(first["n2_onset"].iloc[0])
        k = 0
        for i in np.flatnonzero(s == "N2"):
            if t[i] <= t_first or i == 0 or s[i - 1] not in ("W", "N1") \
                    or not np.isclose(t[i] - t[i - 1], EPOCH_S):
                continue
            j = i                        # walk back over the contiguous W/N1 run
            while (j > 0 and s[j - 1] in ("W", "N1") and np.isclose(t[j] - t[j - 1], EPOCH_S)
                   and t[i] - t[j - 1] <= self.max_pre_n2_s):
                j -= 1
            start, stop = max(t[j], rec_start), min(t[i], rec_stop)
            if stop - start < EPOCH_S:
                continue
            k += 1
            rows.append(pd.DataFrame({"type": ["SleepOnsetMarker"], "start": [start],
                                      "duration": [stop - start], "stop": [stop],
                                      "n2_onset": [t[i]], "episode": [k]}))
        return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--arrays", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from neuralbench.data import Data
    _quiet_neuro_logs()
    cfg = _task_data_config("eeg", "sleep_onset", None, args.data, {
        "batch_size": 256, "seed": 42, "num_workers": 0, "pin_memory": False,
        "persistent_workers": False,
        "study.annotate_sleep_onset.name": "AddSleepEpisodes",
        "target.cap_s": 1200.0, "sampler": None})
    data = Data(**cfg)
    loaders = data.prepare()
    events = data.study.run()
    epochs = {tl: stage_epochs(g) for tl, g in events.groupby("timeline", sort=False)}

    # windows of every (timeline, episode), in time order
    groups = defaultdict(list)
    for split_id, split in enumerate(("train", "val")):
        ds = loaders[split].dataset
        for i, seg in enumerate(ds.segments):
            trig = seg.trigger
            ep = int(trig._get_field_or_extra("episode"))
            groups[(split_id, seg.timeline, ep)].append((seg.start, i))
    print("episodes", len(groups), "| first-onset", sum(k[2] == 0 for k in groups))

    sig, ep_start, ep_len, ep_split, ep_subj, ep_ep, stage, ep_stage_off = \
        [], [], [], [], [], [], [], []
    first = {0: {}, 1: {}}                       # split -> {first window bytes: stages}
    off = 0
    for (split_id, tl, ep), items in sorted(groups.items(), key=lambda kv: kv[0][:2] + (kv[0][2],)):
        items.sort()
        starts = np.array([s for s, _ in items])
        assert np.allclose(np.diff(starts), 5.0), f"non-contiguous episode {tl} {ep}"
        ds = loaders[("train", "val")[split_id]].dataset
        wins, ys, subj = [], [], None
        for _, i in items:
            d = ds[i].data
            x = np.asarray(to_numpy(d["neuro"]), np.float32)
            wins.append(x[0] if x.ndim == 3 else x)
            ys.append(float(np.asarray(to_numpy(d["target"])).reshape(-1)[0]))
            subj = int(np.asarray(to_numpy(d["subject_id"])).reshape(-1)[0])
        ys = np.array(ys)
        assert ys[-1] == 0 and np.allclose(np.diff(ys), -5.0), f"targets {tl} {ep}"
        t_ep, s_ep = epochs[tl]
        centers = starts + 2.5
        idx = np.searchsorted(t_ep, centers, side="right") - 1
        st = np.array([STAGE_CODE.get(s_ep[j], -1) if j >= 0 and centers[n] < t_ep[j] + EPOCH_S
                       else -1 for n, j in enumerate(idx)], np.int8)
        if ep == 0:
            first[split_id][wins[0].astype(np.float32).tobytes()] = st
            continue
        x = np.concatenate(wins, axis=-1)
        sig.append(x.astype(np.float16))
        ep_start.append(off); ep_len.append(x.shape[-1]); off += x.shape[-1]
        ep_split.append(split_id); ep_subj.append(subj); ep_ep.append(ep)
        ep_stage_off.append(sum(len(a) for a in stage)); stage.append(st)

    # stage of every competition window, matched to train.npz / val.npz nights
    out = {}
    for split_id, split in enumerate(("train", "val")):
        d = np.load(args.arrays / f"{split}.npz")
        X, y = d["X"], d["y"]
        starts = np.flatnonzero(np.r_[True, y[1:] > y[:-1]])
        ends = np.r_[starts[1:], len(y)]
        fs = np.full(len(y), -1, np.int8)
        for a, b in zip(starts, ends):
            st = first[split_id].get(X[a].astype(np.float32).tobytes())
            assert st is not None and len(st) == b - a, f"{split}: night at {a} not matched"
            fs[a:b] = st
        out[f"first_stage_{split}"] = fs
        print(split, "first-onset stages W/N1/REM/other:",
              [(fs == c).sum() for c in (0, 1, 2, -1)])

    np.savez(args.out, sig=np.concatenate(sig, axis=-1), ep_start=np.array(ep_start),
             ep_len=np.array(ep_len), ep_split=np.array(ep_split, np.int8),
             ep_subject=np.array(ep_subj), ep_episode=np.array(ep_ep),
             stage=np.concatenate(stage), ep_stage_off=np.array(ep_stage_off), **out)
    n_win = sum(ep_len) // 600
    print(f"re-onset episodes {len(ep_len)} | windows {n_win} | "
          f"train {sum(l for l, s in zip(ep_len, ep_split) if s == 0) // 600} "
          f"val {sum(l for l, s in zip(ep_len, ep_split) if s == 1) // 600}")


if __name__ == "__main__":
    main()
