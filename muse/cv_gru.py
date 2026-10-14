"""Participant-grouped 5-fold CV of GRU configurations on train+val (500 recordings).

Out-of-fold (OOF) per-recording W-bMAE over all 500 recordings is the model-
selection score (the 40 test recordings, the warm-up leaderboard set, are
only scored by the average of the fold models).

    python muse/cv_gru.py --name base --out <dir> [--cfg '{"hidden": 128}'] [--seeds 0 1]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import class_values, decode, features, load, score, structure, window_weight  # noqa: E402
from train_gru import posterior, train_one  # noqa: E402
from mlib import K, class_of  # noqa: E402


DEV = False
START = False           # append recording-start features (first window) to every step
PGRID = False           # append one input: log-odds that the recording start is a device start
FEAT = "v1"
POST = None             # None | "class0" | "extra": use post-N2 windows of training recordings


def build():
    import train_gru
    from features import channel_masks
    parts = {s: load(s) for s in ("train", "val", "test")}
    feats = {s: features(s, version=FEAT) for s in parts}
    train_gru.CH_MASK = channel_masks(feats["train"].shape[1])
    Ftv = np.concatenate([feats["train"], feats["val"]])
    mu, sd = Ftv.mean(0), Ftv.std(0) + 1e-6
    from mlib import ARR, meta
    from features import start_features
    seqs, subj, y_all, k_all, rec_all, r_all = [], [], [], [], [], []
    if START:
        fs = float(meta()["sfreq"])
        st = {s: np.stack([start_features(parts[s]["sig"][:, o:o + 640], fs)
                           for o in parts[s]["rec_off"]]) for s in parts}
        st_all = np.concatenate([st["train"], st["val"]])
        st_mu, st_sd = st_all.mean(0), st_all.std(0) + 1e-6
        build.start_norm = (st_mu, st_sd)
    train_seqs = []
    test = None
    off = 0
    post = ({s: dict(np.load(ARR / f"post_{s}.npz")) for s in ("train", "val")} if POST else None)
    for s in ("train", "val", "test"):
        d = parts[s]
        rec, k, N, r = structure(d)
        Fz = ((feats[s] - mu) / sd).astype(np.float32)
        ss = []
        for i in np.unique(rec):
            idx = np.flatnonzero(rec == i)
            x = Fz[idx]
            if START:
                x = np.concatenate([x, np.tile((st[s][i] - st_mu) / st_sd, (len(x), 1))], 1).astype(np.float32)
            if PGRID:                    # placeholder column, filled per fold
                x = np.concatenate([x, np.zeros((len(x), 1), np.float32)], 1)
            if DEV:                                  # + deviation from the running mean
                x = np.concatenate([x, x - np.cumsum(x, 0) / np.arange(1, len(x) + 1)[:, None]], 1).astype(np.float32)
            ww = window_weight(d["y"][idx].astype(float), N[idx]).astype(np.float32)
            ss.append((x, k[idx], class_of(r[idx]), idx + (off if s != "test" else 0), ww,
                       r[idx].astype(np.float32)))
            if POST and s != "test":
                pf = post[s]
                xp = ((pf["feat"][pf["rec"] == i] - mu) / sd).astype(np.float32)
                if START:
                    xp = np.concatenate([xp, np.tile((st[s][i] - st_mu) / st_sd, (len(xp), 1))], 1).astype(np.float32)
                if PGRID:
                    xp = np.concatenate([xp, np.zeros((len(xp), 1), np.float32)], 1)
                n = len(idx)
                lab = 0 if POST == "class0" else K
                train_seqs.append((np.concatenate([x, xp]), np.r_[k[idx], n + np.arange(len(xp))],
                                   np.r_[class_of(r[idx]), np.full(len(xp), lab)], None,
                                   np.r_[ww, np.full(len(xp), ww[-1], np.float32)],
                                   np.r_[r[idx], np.zeros(len(xp))].astype(np.float32)))
            elif s != "test":
                train_seqs.append(ss[-1])
        if s == "test":
            test = (d["y"].astype(float), k, rec, ss)
            continue
        seqs += ss
        subj += list(d["rec_subject"])
        y_all.append(d["y"].astype(float)); k_all.append(k); rec_all.append(rec + len(rec_all) * 100000)
        r_all.append(r)
        off += len(d["y"])
    if START:                       # channel masks for v1 + per-channel start features
        train_gru.CH_MASK = channel_masks(feats["train"].shape[1] + 16)
    if PGRID:                       # the extra scalar depends on all channels: never dropped
        train_gru.CH_MASK = np.concatenate([train_gru.CH_MASK, np.zeros((4, 1), bool)], 1)
    build.norm = (mu, sd)
    return (seqs, np.array(subj), np.concatenate(y_all), np.concatenate(k_all),
            np.concatenate(rec_all), np.concatenate(r_all), test, train_seqs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = json.loads(args.cfg)
    global DEV, FEAT, POST, START, PGRID
    DEV = bool(cfg.pop("dev", False))
    START = bool(cfg.pop("start", False))
    PGRID = bool(cfg.pop("pgrid", False))
    FEAT = cfg.pop("feat", "v1")
    POST = cfg.get("post")
    seqs, subj, y, k, rec, r, (yt, kt, rect, tseqs), train_seqs = build()
    values = class_values(r)
    lat = cfg.get("head") in ("lattice", "gated")
    gated = cfg.get("head") == "gated"
    if gated or PGRID:
        from features import start_features
        from sklearn.linear_model import LogisticRegression
        from mlib import load as _load, meta as _meta
        fs = float(_meta()["sfreq"])
        def starts(split):
            d = _load(split)
            return np.stack([start_features(d["sig"][:, o:o + 640], fs) for o in d["rec_off"]])
        st_tv = np.concatenate([starts("train"), starts("val")]); st_te = starts("test")
        grid_tv = np.array([abs(s_[5][-1]) < 1e-3 for s_ in seqs])
    from mlib import CELL_VALUES, N_CELLS
    width = N_CELLS if lat else K
    if lat:
        values = CELL_VALUES
    oof = np.zeros((len(y), width), np.float32)
    pt = np.zeros((len(yt), width), np.float32)
    t0 = time.time()
    for f, (tr, te) in enumerate(GroupKFold(5).split(np.zeros(len(seqs)), groups=subj)):
        if PGRID:                                   # fill the start log-odds column
            from sklearn.model_selection import cross_val_predict, StratifiedKFold
            lr = LogisticRegression(C=0.1, max_iter=5000)
            mu_s, sd_s = st_tv[tr].mean(0), st_tv[tr].std(0) + 1e-6
            Z_tr, Z_te, Z_test = (st_tv[tr] - mu_s) / sd_s, (st_tv[te] - mu_s) / sd_s, (st_te - mu_s) / sd_s
            p_tr = cross_val_predict(lr, Z_tr, grid_tv[tr], cv=StratifiedKFold(5, shuffle=True, random_state=f),
                                     method="predict_proba")[:, 1]       # nested: realistic noise
            lr.fit(Z_tr, grid_tv[tr])
            logit = lambda p: np.clip(np.log(p + 1e-6) - np.log(1 - p + 1e-6), -6, 6) / 3.0
            for i, p in zip(tr, p_tr):
                seqs[i][0][:, -1] = logit(p); train_seqs[i][0][:, -1] = logit(p)
            for i, p in zip(te, lr.predict_proba(Z_te)[:, 1]):
                seqs[i][0][:, -1] = logit(p)
            for j, p in enumerate(lr.predict_proba(Z_test)[:, 1]):
                tseqs[j][0][:, -1] = logit(p)
        trs = [train_seqs[i] for i in tr]
        pg_te = pg_test = None
        if gated:                                   # P(on-grid) from the recording start
            mu_s, sd_s = st_tv[tr].mean(0), st_tv[tr].std(0) + 1e-6
            clf = LogisticRegression(C=0.1, max_iter=5000).fit((st_tv[tr] - mu_s) / sd_s, grid_tv[tr])
            pg_te = clf.predict_proba((st_tv[te] - mu_s) / sd_s)[:, 1]
            pg_test = clf.predict_proba((st_te - mu_s) / sd_s)[:, 1]
        for seed in args.seeds:
            m = train_one(100 * f + seed, trs, None, args.epochs, values, [], cfg)
            oof += posterior(m, [seqs[i] for i in te], len(y), lat, pg_te) / len(args.seeds)
            pt += posterior(m, tseqs, len(yt), lat, pg_test) / (5 * len(args.seeds))
    pw = 1.0 - cfg.get("alpha", 0.0)
    w_oof, b_oof, _ = score(y, decode(oof, k, values, power=pw), rec)
    w_te, b_te, _ = score(yt, decode(pt, kt, values, power=pw), rect)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / f"oof_{args.name}.npy", oof.astype(np.float32))
    np.save(args.out / f"test_{args.name}.npy", pt.astype(np.float32))
    res = {"name": args.name, "cfg": cfg, "epochs": args.epochs, "seeds": args.seeds,
           "oof_wbmae": w_oof, "test_wbmae": w_te, "oof_bmae": b_oof, "sec": time.time() - t0}
    with open(args.out / "cv_results.jsonl", "a") as fh:
        fh.write(json.dumps(res) + "\n")
    print(f"{args.name:14s} OOF W-bMAE {w_oof:6.2f} | test {w_te:6.2f} | {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
