"""Assemble a REVE-ensemble submission folder from Kaggle soups.

    python package_ensemble.py --out ../submissions/reve_ens \
        --member <weights_*.pt>:<results.jsonl>:<tag> [--member ...] \
        [--tta] [--decode auto|w_bmae|w_severity]

Each member is one soup checkpoint plus the ``results.jsonl`` row holding its
held-out temperature. LoRA is merged into plain weights and ``final_layer``
dropped (``package_reve.convert``); weights are stored in fp16. Writes
``reve_<i>.pt`` per member, ``model.npz`` (class values, decision weights,
per-member temperatures, TTA flag, decode setting), REVE's position bank
and ``reve_ensemble_template.py`` as ``submission.py``.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

import sleepkit as sk
from package_reve import convert

HERE = Path(__file__).parent
ARRAYS = HERE.parents[1] / "data/arrays"
BANK = Path.home() / "mne_data/reve_positions.json"
# (embed_dim, heads, freqs) of the published REVE checkpoints (config.json)
REVE_DIMS = {"brain-bzh/reve-base": (512, 8, 4), "brain-bzh/reve-large": (1216, 19, 5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", action="append", required=True,
                    help="weights.pt:results.jsonl:tag")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--decode", default="auto",
                    choices=["auto", "w_bmae", "w_severity"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    temps, amps, n_cls, dims, values = [], [], [], [], None
    for i, spec in enumerate(args.member):
        weights, results, tag = spec.split(":")
        res = next(r for r in map(json.loads, Path(results).read_text().splitlines())
                   if r.get("tag") == tag)
        v = np.asarray(res.get("class_values") or
                       np.load(Path(results).parent / "class_values.npy"), float)
        # shared 18-class space: first 17 values identical, the rest all 600 s
        v18 = np.r_[v[:17], 600.0]
        assert np.all(v[17:] == 600.0), "classes beyond the 18th must decode to 600 s"
        assert values is None or np.allclose(values, v18), "class values differ"
        values = v18
        n_cls.append(len(v))
        dims.append(REVE_DIMS[res["cfg"].get("backbone", "brain-bzh/reve-base")])
        state = torch.load(weights, map_location="cpu", weights_only=True)
        torch.save(convert(state), out / f"reve_{i}.pt")
        temps.append(res["temperature"])
        amps.append(bool(res["cfg"].get("amp", False)))
        print(f"member {i}: {tag} T={res['temperature']:.3f} amp={amps[-1]}")

    ytr = np.load(ARRAYS / "train.npz")["y"]
    np.savez(out / "model.npz",
             class_values=values.astype(np.float64),
             w_bmae=sk.metric_weights(ytr),
             w_severity=sk.metric_weights(ytr, sk.SEVERITY),
             temperatures=np.array(temps, np.float64),
             member_weights=np.ones(len(temps)),
             amp=np.array(amps, bool),
             member_classes=np.array(n_cls),
             member_dims=np.array(dims),
             tta=np.bool_(args.tta),
             decode=np.str_(args.decode))
    shutil.copyfile(BANK, out / "reve_positions.json")
    (out / "reve_positions.json").chmod(0o644)
    shutil.copy(HERE / "reve_ensemble_template.py", out / "submission.py")
    print("packaged", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
