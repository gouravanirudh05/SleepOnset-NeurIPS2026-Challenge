"""Assemble a REVE submission folder from a Kaggle round-2 checkpoint.

    python package_reve.py --weights <weights_*.pt> --results <results.jsonl>
        --tag <tag> --out ../submissions/reve_ft [--w-spectral 0.3]

- Drops braindecode's unused ``final_layer``; merges LoRA (W + B A * a/r)
  into plain weights so inference needs no LoRA code.
- Stores weights in fp16 (loaded back as fp32).
- Copies REVE's position bank and writes ``model.npz`` (class values,
  decision weights, temperature, amplitude flag, optional spectral LogReg).
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

import sleepkit as sk

A = Path.home() / "Desktop/NeurIPS/data/arrays"
HERE = Path(__file__).parent
BANK = Path.home() / "mne_data/reve_positions.json"
LORA_SCALE = 32 / 16


def convert(state):
    out = {}
    for k, v in state.items():
        if k.startswith("backbone.final_layer"):
            continue
        if "lora_A" in k or "lora_B" in k:
            continue
        if k.endswith(".base.weight"):
            stem = k[: -len(".base.weight")]
            a = state[stem + ".lora_A"].float()
            b = state[stem + ".lora_B"].float()
            v = (v.float() + (b @ a) * LORA_SCALE).half()
            k = stem + ".weight"
        out[k] = v.half() if v.is_floating_point() else v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--w-spectral", type=float, default=0.0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    res = next(json.loads(l) for l in Path(args.results).read_text().splitlines()
               if json.loads(l).get("tag") == args.tag)
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    torch.save(convert(state), out / "reve_sleep.pt")
    shutil.copyfile(BANK, out / "reve_positions.json")
    (out / "reve_positions.json").chmod(0o644)

    ytr = np.load(A / "train.npz")["y"]
    values = np.load(Path(args.results).parent / "class_values.npy")
    params = dict(
        class_values=values.astype(np.float64),
        w_bmae=sk.metric_weights(ytr), w_severity=sk.metric_weights(ytr, sk.SEVERITY),
        temperature=np.float64(res["temperature"]),
        amp=np.bool_(res["cfg"].get("amp", False)),
        w_spectral=np.float64(args.w_spectral),
    )
    if args.w_spectral > 0:
        # Spectral LogReg fitted on the same training subjects as REVE.
        spec = sk.flatten_channels(np.load(A / "spec_train.npy"), "pool")
        mu, sd = spec.mean(0), spec.std(0) + 1e-6
        lr = LogisticRegression(C=0.1, max_iter=3000).fit((spec - mu) / sd,
                                                          sk.to_class(ytr))
        assert lr.coef_.shape[0] == len(values)
        params.update(spec_mean=mu, spec_std=sd, lr_coef=lr.coef_,
                      lr_intercept=lr.intercept_)
    else:
        params.update(spec_mean=np.zeros(1), spec_std=np.ones(1),
                      lr_coef=np.zeros((len(values), 1)), lr_intercept=np.zeros(len(values)))
    np.savez(out / "model.npz", **params)
    shutil.copy(HERE / "reve_submission_template.py", out / "submission.py")
    print("packaged", sorted(p.name for p in out.iterdir()),
          f"temperature={res['temperature']:.3f} amp={params['amp']} w_spectral={args.w_spectral}")


if __name__ == "__main__":
    main()
