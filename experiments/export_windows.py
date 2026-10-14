"""Export the Sleep-EDF competition splits to plain numpy arrays.

Reads the prepared neuralbench task exactly as the benchmark does (same
filtering, windows, targets and subject-level split) and writes
``<out>/{train,val,test}.npz`` with X (N, C, T) float32, y (N,) seconds and
subject (N,). Every window appears once (no train resampling).

    BENCHOPT_DATA_HOME=~/Desktop/NeurIPS/data \
        python experiments/export_windows.py --out ~/Desktop/NeurIPS/data/arrays
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_utils.nb_task import load_task  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data_dir = Path(os.environ["BENCHOPT_DATA_HOME"]) / "neural_compet"
    loaders, meta = load_task("eeg", "sleep_onset", data_dir=data_dir,
                              seed=42, batch_size=256)
    for split in ("train", "val", "test"):
        ds = loaders[split].dataset
        dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False,
                                         collate_fn=lambda b: b)
        X, y, subj = [], [], []
        for batch in dl:
            for xi, yi, info in batch:
                X.append(xi.numpy())
                y.append(float(yi))
                subj.append(info["subject_id"])
        X = np.stack(X).astype(np.float32)
        np.savez(args.out / f"{split}.npz", X=X, y=np.array(y, np.float32),
                 subject=np.array(subj))
        print(split, X.shape, f"subjects={len(set(subj))}", flush=True)

    keep = {k: meta[k] for k in ("sfreq", "ch_names", "n_chans", "n_times")}
    (args.out / "meta.json").write_text(json.dumps(keep, indent=2))
    print(keep)


if __name__ == "__main__":
    main()
