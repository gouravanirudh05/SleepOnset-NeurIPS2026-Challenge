"""Paired participant-bootstrap comparison of CV runs (single groups, no trim gate).

    python muse/pair_compare.py --cv ../data/muse_runs/r6 PRE_cls_reve:A_cls_reve PRE_lat:A_lat
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlib  # noqa: E402
from r6_analyse import boot, to_cells  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", type=Path, required=True)
    ap.add_argument("pairs", nargs="+", help="new:baseline")
    args = ap.parse_args()
    files = {p.stem: p for p in args.cv.rglob("oof_*.npy")}
    res = {json.loads(l)["name"]: json.loads(l) for f in args.cv.rglob("cv_results.jsonl")
           for l in f.read_text().splitlines()}
    ds = [mlib.load("train"), mlib.load("val")]
    st = [mlib.structure(d) for d in ds]
    y = np.concatenate([d["y"] for d in ds]).astype(float)
    k = np.concatenate([s[1] for s in st])
    rec = np.concatenate([s[0] + 100000 * i for i, s in enumerate(st)])
    subj = np.concatenate([d["rec_subject"] for d in ds])
    for pair in args.pairs:
        a, b = pair.split(":")
        if f"oof_{a}" not in files or f"oof_{b}" not in files:
            print(f"  {pair}: missing")
            continue
        wa, _, pa = mlib.score(y, mlib.decode(to_cells(np.load(files[f"oof_{a}"])), k, mlib.CELL_VALUES), rec)
        wb, _, pb = mlib.score(y, mlib.decode(to_cells(np.load(files[f"oof_{b}"])), k, mlib.CELL_VALUES), rec)
        m, ci = boot(pb, pa, subj)
        print(f"  {a:22s} {wa:6.2f} vs {b:18s} {wb:6.2f}: delta {m:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]   "
              f"test {res.get(a, {}).get('test_wbmae', float('nan')):.2f} vs {res.get(b, {}).get('test_wbmae', float('nan')):.2f}")


if __name__ == "__main__":
    main()
