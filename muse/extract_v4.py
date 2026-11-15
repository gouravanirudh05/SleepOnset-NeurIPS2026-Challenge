"""Unpack a packaged v4 submission (``muse_v4.pt``) back into build inputs.

Writes, from the checkpoint alone:
- ``<runs>/group_<name>.pt`` + ``norm.npz``: every GRU group in the format
  ``package_v4.py --group`` reads (REVE groups keep their ``reve_mu/sd``);
- ``<kout>/reve_full.pt``: the REVE window model (LoRA already merged);
- ``<kout>/reve_positions.json``: its electrode positions (``package_v4.py --bank``);
- ``<kout>/reve_test_full.npy``: REVE log-probabilities of every test window,
  in export order (what ``cv_gru.py`` stacks for test).

Not recoverable: ``reve_oof_tv.npy``. The out-of-fold train+val
log-probabilities came from the Kaggle fold models; the checkpoint only holds
the model trained on all of train+val, whose train predictions are in-sample.

    python muse/extract_v4.py --sub <unzipped submission dir> \
        --runs ../data/muse_runs/reve_tv --kout ../data/kaggle_out/muse_reve
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mlib import OFFICIAL, load, meta, windows  # noqa: E402

CHANNELS = ("TP9", "AF7", "AF8", "TP10")


def group_name(cfg):
    parts = ["lat" if cfg.get("head") == "lattice" else "cls"]
    parts += ["reve"] if cfg.get("reve") else []
    parts += ["dev"] if cfg.get("dev") else []
    parts += [f"post{cfg['post']}"] if cfg.get("post") else []
    parts += [f"drop{cfg['drop']}"] if "drop" in cfg else []
    parts += [f"l{cfg['layers']}"] if "layers" in cfg else []
    parts += [f"so{cfg['seed_offset']}"] if "seed_offset" in cfg else []
    return "_".join(str(p).replace(".", "") for p in parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--kout", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    ck = torch.load(args.sub / "muse_v4.pt", map_location="cpu", weights_only=True)
    args.runs.mkdir(parents=True, exist_ok=True)
    args.kout.mkdir(parents=True, exist_ok=True)

    r = ck["reve"]
    for g in ck["groups"]:
        out = dict(g)
        if g["cfg"].get("reve"):
            out.update(reve_mu=r["mu"], reve_sd=r["sd"])
        name = group_name(g["cfg"])
        torch.save(out, args.runs / f"group_{name}.pt")
        print(f"group_{name}.pt: {g['cfg']} seeds={len(g['members'])} inputs={len(g['mu'])}")
    np.savez(args.runs / "norm.npz", phase=bool(ck["phase"]))
    torch.save(r["state"], args.kout / "reve_full.pt")
    pos = r["pos"].float().numpy().tolist()
    (args.kout / "reve_positions.json").write_text(json.dumps(dict(zip(CHANNELS, pos)), indent=1))

    # the submission's own REVE classes (identical to submission_v4_template.py)
    sys.path.insert(0, str(OFFICIAL))
    spec = importlib.util.spec_from_file_location("v4_submission", args.sub / "submission.py")
    sub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sub)
    net = sub.REVEWin(int(r["n_classes"]))
    net.load_state_dict({k: v.float() for k, v in r["state"].items()}, strict=True)
    net.backbone.default_pos = r["pos"].float()
    net.eval()

    m = meta()
    X = windows(load("test"), float(m["sfreq"]), int(m["n_times"]))      # (N, 4, T), TP9..TP10
    t, lp = time.time(), []
    with torch.inference_mode():
        for i in range(0, len(X), args.batch):
            xb = torch.as_tensor(np.nan_to_num(X[i:i + args.batch]), dtype=torch.float32)
            lp.append(net(xb).float().numpy())
    lp = np.concatenate(lp).astype(np.float32)
    np.save(args.kout / "reve_test_full.npy", lp)
    print(f"reve_test_full.npy {lp.shape} ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
