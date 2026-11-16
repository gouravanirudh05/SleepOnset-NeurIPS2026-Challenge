"""Train the final ensemble on all 500 train+val recordings (never test).

Each group is one configuration (as in ``cv_gru.py``) trained with several
seeds; ``package_ens.py`` turns the run into a submission.

    python muse/train_final.py --out <dir> --groups '[["h128", {"hidden": 128, "emb": 96}], ...]' --seeds 0 1 2 3

``--with-test`` also trains on the 40 test recordings (540 in all), for the
sealed final only: the printed test scores are then in-sample. Input
normalisation stays fitted on train+val, so the shipped inference path is
unchanged.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv_gru  # noqa: E402
import train_gru  # noqa: E402
import mlib  # noqa: E402
from mlib import CELL_VALUES, K, class_values, decode, score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--with-test", action="store_true",
                    help="also train on the 40 test recordings (test scores become in-sample)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    groups = json.loads(args.groups)
    summary, Pt_all = [], []
    for name, cfg in groups:
        cfg = dict(cfg)
        cv_gru.DEV = cfg.get("dev", False)
        cv_gru.FEAT = cfg.get("feat", "v1")
        cv_gru.POST = cfg.get("post")
        cv_gru.REVE = cfg.get("reve", False)
        cv_gru.SIGS = cfg.get("sigs")
        cv_gru.WITH_TEST = args.with_test
        seqs, subj, y, k, rec, r, (yt, kt, rect, tseqs), train_seqs = cv_gru.build()
        print(f"{name}: {len(train_seqs)} training recordings", flush=True)
        mu, sd = cv_gru.build.norm
        extra = {"mu": torch.as_tensor(mu), "sd": torch.as_tensor(sd)}
        if cv_gru.REVE:
            extra.update(reve_mu=torch.as_tensor(cv_gru.build.reve_norm[0]),
                         reve_sd=torch.as_tensor(cv_gru.build.reve_norm[1]))
        values = class_values(r)
        lat = cfg.get("head") in ("lattice", "gated")
        gate, pg_test = None, None
        if cfg.get("head") == "gated":          # P(on-grid) classifier on recording starts
            from features import start_features
            from sklearn.linear_model import LogisticRegression
            from mlib import load as _load, meta as _meta
            fs = float(_meta()["sfreq"])
            st = {s_: np.stack([start_features(_load(s_)["sig"][:, o:o + 640], fs)
                                for o in _load(s_)["rec_off"]]) for s_ in ("train", "val", "test")}
            st_tv = np.concatenate([st["train"], st["val"]])
            grid = np.array([abs(s_[5][-1]) < 1e-3 for s_ in seqs])
            mu_s, sd_s = st_tv.mean(0), st_tv.std(0) + 1e-6
            clf = LogisticRegression(C=0.1, max_iter=5000).fit((st_tv - mu_s) / sd_s, grid)
            pg_test = clf.predict_proba((st["test"] - mu_s) / sd_s)[:, 1]
            gate = {"mu": torch.as_tensor(mu_s), "sd": torch.as_tensor(sd_s),
                    "coef": torch.as_tensor(clf.coef_[0]), "intercept": torch.as_tensor(clf.intercept_)}
        Pt, states = 0, []
        for seed in args.seeds:
            t = time.time()
            m = train_gru.train_one(seed + int(cfg.get("seed_offset", 0)), train_seqs, None,
                                    args.epochs, values, [], cfg)
            states.append({k_: v.detach().cpu() for k_, v in m.state_dict().items()
                           if not k_.startswith("aux.")})          # training-only head
            Pt = Pt + train_gru.posterior(m, tseqs, len(yt), lat, pg_test) / len(args.seeds)
            print(f"  {name} seed {seed} ({time.time()-t:.0f}s)", flush=True)
        w = score(yt, decode(Pt, kt, CELL_VALUES if lat else values), rect)[0]
        print(f"{name}: test W-bMAE {w:.2f}", flush=True)
        # class edges of this process (SLEEP_CLASSES) travel with the group
        torch.save({"cfg": cfg, "members": states, "edges": torch.as_tensor(mlib.EDGES),
                    "values": torch.as_tensor(values), **({"gate": gate} if gate else {}), **extra},
                   args.out / f"group_{name}.pt")
        np.save(args.out / f"test_proba_{name}.npy", Pt.astype(np.float32))
        if not lat:
            Pt_all.append(Pt)
        summary.append({"name": name, "cfg": cfg, "test_wbmae": w})
    np.savez(args.out / "norm.npz", mu=mu, sd=sd, values=values, phase=train_gru.PHASE)
    w = score(yt, decode(np.mean(Pt_all, 0), kt, values), rect)[0] if Pt_all else float("nan")
    print(f"ENSEMBLE of class-head groups: test W-bMAE {w:.2f}", flush=True)
    (args.out / "summary.json").write_text(json.dumps({"groups": summary, "ensemble_test": w}, indent=1))


if __name__ == "__main__":
    main()
