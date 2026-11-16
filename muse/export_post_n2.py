"""Post-N2 windows of the train/val Muse recordings (training data only).

Every Muse recording ends 300 s after its first N2 epoch; the official task
only streams the windows before N2. This reads each BIDS recording (MNE-BIDS,
volts -> microvolts, no filtering: the official extractor's settings),
matches it to its exported recording by the exact first window, and cuts the
rest of the recording after the pre-N2 windows on the same 5-s grid.

Writes ``post_{split}.npz``: ``feat`` (M, D) v1 features of all post-N2 windows,
``rec`` (M,) index of the recording within the split, ``j`` (M,) position after
the last pre-N2 window. With ``--raw <dir>`` also ``<dir>/post_raw_{split}.npz``:
``win`` (M, 4, T) float16 microvolts, ``rec``, ``j`` (for training window
encoders on Kaggle). Test recordings are never read beyond matching.

    python muse/export_post_n2.py [--raw <dir>]
"""

import sys
from pathlib import Path

import mne
import numpy as np
from mne_bids import BIDSPath, read_raw_bids

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import window_features  # noqa: E402
from mlib import ARR, load, meta  # noqa: E402

BIDS = Path(__file__).resolve().parents[2] / "data/muse/Interaxon2026Muse/download/nm000287"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--splits", nargs="+", default=["train", "val"],
                    help="splits to export; 'test' only for the 540-recording final (train_final --with-test)")
    args = ap.parse_args()
    mne.set_log_level("ERROR")
    m = meta()
    T, fs = int(m["n_times"]), float(m["sfreq"])
    keys, snip = [], []                 # first 32 samples of every exported recording
    for split in ("train", "val", "test"):
        d = load(split)
        for i, o in enumerate(d["rec_off"]):
            keys.append((split, i, int(d["rec_n"][i])))
            snip.append(d["sig"][:, o:o + 32].astype(np.float64).ravel())
    snip = np.array(snip)
    out = {s: [] for s in args.splits}
    matched = 0
    for vhdr in sorted(BIDS.glob("sub-*/ses-*/eeg/*_eeg.vhdr")):
        ent = vhdr.name.split("_")
        bp = BIDSPath(root=BIDS, subject=ent[0][4:], session=ent[1][4:], task="sleeponset",
                      datatype="eeg", suffix="eeg", extension=".vhdr")
        raw = read_raw_bids(bp, verbose="ERROR")
        raw = raw.pick(m["ch_names"])
        x = raw.get_data() * 1e6
        dist = np.abs(snip - x[:, :32].ravel()[None]).max(1)
        if dist.min() > 1e-3:           # float32 export vs float64 read
            continue
        split, i, n = keys[int(dist.argmin())]
        matched += 1
        if split not in out:
            continue
        post = x[:, n * T:]
        q = post.shape[1] // T
        if q == 0:
            continue
        W = post[:, :q * T].reshape(4, q, T).transpose(1, 0, 2)
        out[split].append((i, window_features(W, fs), W.astype(np.float16) if args.raw else None))
    print("matched recordings:", matched)
    for split, items in out.items():
        feat = np.concatenate([f for _, f, _ in items])
        rec = np.concatenate([np.full(len(f), i) for i, f, _ in items])
        j = np.concatenate([np.arange(len(f)) for _, f, _ in items])
        np.savez(ARR / f"post_{split}.npz", feat=feat, rec=rec, j=j)
        if args.raw:
            args.raw.mkdir(parents=True, exist_ok=True)
            np.savez(args.raw / f"post_raw_{split}.npz", win=np.concatenate([w for _, _, w in items]), rec=rec, j=j)
        print(split, "post-N2 windows", feat.shape, "recordings", len(items),
              "per rec median", int(np.median(np.bincount(rec)[np.bincount(rec) > 0])))


if __name__ == "__main__":
    main()
