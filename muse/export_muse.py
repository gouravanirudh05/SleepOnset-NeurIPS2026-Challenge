"""Export the public Muse warm-up task (NEMAR nm000287) to plain arrays.

Runs the official streamed task ``eeg/_sleep_onset_stream`` through the
latest competition ``benchmark_utils`` (so windows, targets and the
train/val/test split are exactly the benchmark's): 5-s windows at 128 Hz,
unfiltered, in microvolts, tiling each recording from its start to its first
N2 epoch. Windows of a recording are contiguous, so each recording is stored
as one continuous signal plus its per-window targets.

Writes ``<out>/{train,val,test}.npz``:
    sig (4, S) float32 uV        all recordings of the split, concatenated
    rec_off, rec_n (R,)          sample offset and number of windows per recording
    rec_id, rec_subject (R,)     recording id and participant id
    y (N,) float32               target of every window (seconds to N2, capped 600)
and ``meta.json`` (sfreq, ch_names, n_times).

    python muse/export_muse.py --data ~/Desktop/Sleep/data/muse --out ~/Desktop/Sleep/data/muse_arrays
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

OFFICIAL = Path(__file__).resolve().parents[2] / "2026-competition-latest/tracks/sleep_onset"
sys.path.insert(0, str(OFFICIAL))
from benchmark_utils.data import to_numpy  # noqa: E402
from benchmark_utils.nb_task import load_task  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    loaders, meta = load_task("eeg", "_sleep_onset_stream", data_dir=args.data,
                              device="cpu", batch_size=256, seed=0, num_workers=0,
                              target_transform=lambda y: y.reshape(()))
    T, fs = int(meta["n_times"]), float(meta["sfreq"])
    for split in ("train", "val", "test"):
        ds = loaders[split].dataset
        recs = defaultdict(list)
        for i in range(len(ds)):
            X, y, info = ds[i]
            recs[int(info["record_id"])].append(
                (float(info["onset"]), np.asarray(to_numpy(X), np.float32), float(y),
                 int(info.get("subject_id", -1))))
        sig, off, nwin, rid, subj, ys = [], [], [], [], [], []
        o = 0
        for r in sorted(recs):
            items = sorted(recs[r], key=lambda t: t[0])
            onsets = np.array([t[0] for t in items])
            assert np.allclose(onsets, T / fs * np.arange(len(items))), f"rec {r} not contiguous from 0"
            yy = np.array([t[2] for t in items])
            assert yy[-1] <= 5.0 and np.all(np.diff(np.minimum(yy, 600)) <= 0), f"rec {r} targets"
            x = np.concatenate([t[1] for t in items], axis=-1)
            sig.append(x); off.append(o); nwin.append(len(items)); o += x.shape[-1]
            rid.append(r); subj.append(items[0][3]); ys.append(yy)
        np.savez(args.out / f"{split}.npz", sig=np.concatenate(sig, -1), rec_off=np.array(off),
                 rec_n=np.array(nwin), rec_id=np.array(rid), rec_subject=np.array(subj),
                 y=np.concatenate(ys).astype(np.float32))
        n = np.array(nwin)
        print(f"{split}: {len(n)} recordings, {len(set(subj))} participants, {n.sum()} windows, "
              f"windows/rec min/median/max {n.min()}/{int(np.median(n))}/{n.max()}", flush=True)
    keep = {k: meta[k] for k in ("sfreq", "ch_names", "n_chans", "n_times")}
    (args.out / "meta.json").write_text(json.dumps(keep, indent=2, default=str))
    print(keep)


if __name__ == "__main__":
    main()
