"""Participant-grouped 5-fold CV of GRU configurations on train+val (500 recordings).

Out-of-fold (OOF) per-recording W-bMAE over all 500 recordings is the model-
selection score (the 40 test recordings, the warm-up leaderboard set, are
only scored by the average of the fold models).

    python muse/cv_gru.py --name base --out <dir> [--cfg '{"hidden": 128}'] [--seeds 0 1]
"""

import argparse
import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold, KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlib import class_values, decode, features, load, score, structure, window_weight  # noqa: E402
from train_gru import posterior, train_one  # noqa: E402
from mlib import K, class_of  # noqa: E402


DEV = False
START = False           # append recording-start features (first window) to every step
PGRID = False           # append one input: log-odds that the recording start is a device start
FEAT = "v1"
POST = None             # None | "class0" | "extra": use post-N2 windows of training recordings
SYNTH = 0               # synthetic trimmed crops per long on-grid training recording
REVE = False            # append stacked per-window log-probabilities (out-of-fold for train+val):
                        # True = per-window REVE, or a list of "<kaggle_out subdir>/<prefix>" sources
EMB = None              # cfg "femb": {"enc": "reve"|"cbramod", "dim": n}: PCA of frozen pretrained-encoder
                        # embeddings (muse/embed_frozen.py), appended after the stacked log-probs
SIGS = None             # channel-subset features: indices into (TP9, AF7, AF8, TP10, AF7-AF8, TP9-TP10)
KOUT = Path(__file__).resolve().parents[2] / "data/kaggle_out"
EXT = Path(os.environ.get("SLEEP_EXT", Path(__file__).resolve().parents[2] / "data/external"))
PRE = None              # cfg "pretrain": {"sets": ["boas", "hmc", "sedf"], "epochs": 10, "kinds": [0, 1],
                        # "max_win": 720, "lr": ..., "ft_lr": ..., "joint": false}: sleep-onset episodes
                        # from public sleep datasets (export_external.py); pretrain once per seed, then
                        # fine-tune in every fold ("joint": add them to every fold's training set instead)


def reve_sources():
    return ["muse_reve/reve"] if REVE is True else list(REVE)


def make_synth(parts, mu, sd, seed=123):
    """Synthetic trimmed recordings: random crops of long on-grid train/val
    nights starting 15.2-24.9 min before N2 at an arbitrary sample offset
    (off the 30-s grid, no device-start transient), windowed like the task."""
    from features import start_features, window_features
    rng = np.random.default_rng(seed)
    out, g = [], 0                                   # g: index in seqs (train then val)
    for s in ("train", "val"):
        d = parts[s]
        rec, k, N, r = structure(d)
        for i, (o, n) in enumerate(zip(d["rec_off"], d["rec_n"])):
            m = rec == i
            onset = int(n) * 640                     # on-grid: last window ends at N2
            if abs(r[m][-1]) < 1e-3 and onset / 128 >= 15.2 * 60 + 10:
                for _ in range(SYNTH):
                    dur = rng.uniform(15.2 * 60, min(24.9 * 60, onset / 128 - 5))
                    start = onset - int(round(dur * 128))
                    if start % 3840 == 0:            # never land back on the 30-s grid
                        start += 1
                    nw = (onset - start) // 640
                    W = d["sig"][:, o + start:o + start + nw * 640].reshape(4, nw, 640).transpose(1, 0, 2)
                    rr = (onset - (start + (np.arange(nw) + 1) * 640)) / 128.0
                    x = ((window_features(W, 128.0) - mu) / sd).astype(np.float32)
                    if PGRID:
                        x = np.concatenate([x, np.zeros((nw, 1), np.float32)], 1)
                    kk = np.arange(nw)
                    ww = window_weight(np.minimum(rr, 600.0), np.full(nw, nw)).astype(np.float32)
                    out.append(((x, kk, class_of(rr), None, ww, rr.astype(np.float32)), g,
                                start_features(W[0], 128.0)))
            g += 1
    print(f"synthetic trimmed recordings: {len(out)}", flush=True)
    return out


def build():
    import train_gru
    from features import channel_masks
    parts = {s: load(s) for s in ("train", "val", "test")}
    feats = {s: features(s, version=FEAT) for s in parts}
    train_gru.CH_MASK = channel_masks(feats["train"].shape[1])
    n_base = feats["train"].shape[1]
    if SIGS is not None:       # keep only the features of the chosen signals (6 x 35 layout)
        cols = np.concatenate([np.arange(s_ * 35, (s_ + 1) * 35) for s_ in SIGS])
        feats = {s: feats[s][:, cols] for s in feats}
        train_gru.CH_MASK = channel_masks(210)[:, cols]
        n_base = len(cols)
    if REVE:                   # stacked REVE log-probs: OOF on train+val, full model on test
        oof = np.concatenate([np.load(KOUT / f"{src}_oof_tv.npy") for src in reve_sources()], 1)
        rv = {"train": oof[:len(feats["train"])], "val": oof[len(feats["train"]):],
              "test": np.concatenate([np.load(KOUT / f"{src}_test_full.npy") for src in reve_sources()], 1)}
        assert len(rv["val"]) == len(feats["val"]) and len(rv["test"]) == len(feats["test"])
        rmu, rsd = oof.mean(0), oof.std(0) + 1e-6
        build.reve_norm = (rmu, rsd)
        feats = {s: np.concatenate([feats[s], (rv[s] - rmu) / rsd], 1) for s in feats}
    if EMB:                    # frozen embeddings: PCA fitted on train+val (no labels involved)
        from sklearn.decomposition import PCA
        from mlib import ARR as _ARR
        E = {s: np.load(_ARR / f"emb_{EMB['enc']}_{s}.npy").reshape(len(feats[s]), -1).astype(np.float32)
             for s in feats}
        pca = PCA(int(EMB["dim"]), random_state=0).fit(np.concatenate([E["train"], E["val"]]))
        build.emb_pca = (pca.mean_.astype(np.float32), pca.components_.astype(np.float32))
        feats = {s: np.concatenate([feats[s], pca.transform(E[s]).astype(np.float32)], 1) for s in feats}
    Ftv = np.concatenate([feats["train"], feats["val"]])
    mu, sd = Ftv.mean(0), Ftv.std(0) + 1e-6
    if REVE or EMB:            # stacked columns use all channels: never dropped by channel augmentation
        train_gru.CH_MASK = np.concatenate([channel_masks(n_base), np.zeros((4, Ftv.shape[1] - n_base), bool)], 1)
        train_gru.N_STACK = Ftv.shape[1] - n_base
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
    build.synth = make_synth(parts, mu, sd) if SYNTH else []
    return (seqs, np.array(subj), np.concatenate(y_all), np.concatenate(k_all),
            np.concatenate(rec_all), np.concatenate(r_all), test, train_seqs)


def ext_features(name):
    """Cached v1 features + episode metadata of one external set (``<name>_feat.npz``)."""
    f = EXT / f"{name}_feat.npz"
    if not f.exists():
        from features import window_features
        d = dict(np.load(EXT / f"{name}.npz"))
        F = []
        for o, n in zip(d["rec_off"], d["rec_n"]):
            X = d["sig"][:, o:o + n * 640].astype(np.float32).reshape(4, n, 640).transpose(1, 0, 2)
            with np.errstate(all="ignore"):
                F.append(window_features(X, 128.0).astype(np.float32))
        np.savez(f, feat=np.concatenate(F), **{k: d[k] for k in ("rec_n", "rec_kind", "rec_lat", "rec_dup",
                                                                    "rec_subject", "y", "stage")})
    return dict(np.load(f))


def ext_seqs(pre, n_stack):
    """External episodes as training sequences in the Muse feature layout. Features are standardised
    per dataset (the devices differ in level, about 10x in power above theta); where TP10 is a copy of
    TP9 (one mastoid-side derivation available) its features are set to 0, as for a dead channel;
    stacked columns are 0 (no REVE outputs for these data)."""
    import train_gru
    out = []
    for name in pre["sets"]:
        e = ext_features(name)
        F = e["feat"].astype(np.float64)
        F[~np.isfinite(F)] = np.nan
        dup_w = np.repeat(e["rec_dup"], e["rec_n"])
        m3 = train_gru.CH_MASK[3][:F.shape[1]]          # features that depend on TP10
        mu, sd = np.zeros(F.shape[1]), np.ones(F.shape[1])
        for j in range(F.shape[1]):
            col = F[~dup_w, j] if m3[j] and (~dup_w).any() else F[:, j]
            col = col[np.isfinite(col)]
            if len(col):
                mu[j], sd[j] = col.mean(), col.std() + 1e-6
        Z = np.nan_to_num((F - mu) / sd, nan=0.0).clip(-8, 8).astype(np.float32)
        Z[dup_w[:, None] & m3[None, :]] = 0.0
        off = np.r_[0, np.cumsum(e["rec_n"])[:-1]]
        n_kept = 0
        for o, n, kind, lat in zip(off, e["rec_n"], e["rec_kind"], e["rec_lat"]):
            if kind not in pre.get("kinds", [0, 1]) or n > pre.get("max_win", 720):
                continue
            x = Z[o:o + n]
            if n_stack:
                x = np.concatenate([x, np.zeros((n, n_stack), np.float32)], 1)
            if DEV:
                x = np.concatenate([x, x - np.cumsum(x, 0) / np.arange(1, n + 1)[:, None]], 1).astype(np.float32)
            kk = np.arange(n)
            r = (float(lat) - 5.0 * (kk + 1)).astype(np.float64)
            ww = window_weight(np.minimum(r, 600.0), np.full(n, n)).astype(np.float32)
            out.append((x, kk, class_of(r), None, ww, r.astype(np.float32)))
            n_kept += 1
        print(f"external {name}: {n_kept} episodes", flush=True)
    return out


STRESS = [("TP9", 0.5), ("TP10", 0.5), ("TP10", 0.0)]      # (channel, dead from this fraction on)


def corrupt(sq, ch, frac, zero_stack):
    """A held-out sequence with channel ``ch`` dead from ``frac`` of the recording on, as
    the streamed template sees it: that channel's features at their training mean (0),
    deviation inputs recomputed from the masked features, and optionally the stacked
    inputs hidden too. Stacked values are otherwise left clean (an optimistic bound: the
    real encoder would see the dead channel)."""
    import train_gru
    D = train_gru.CH_MASK.shape[1]
    x = sq[0].copy()
    base = x[:, :D]
    j0 = int(frac * len(x))
    base[j0:, train_gru.CH_MASK[("TP9", "AF7", "AF8", "TP10").index(ch)]] = 0.0
    if zero_stack and train_gru.N_STACK:
        base[j0:, D - train_gru.N_STACK:] = 0.0
    if DEV:
        x = np.concatenate([base, base - np.cumsum(base, 0) / np.arange(1, len(base) + 1)[:, None]], 1)
    return (x.astype(np.float32),) + tuple(sq[1:])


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
    global DEV, FEAT, POST, START, PGRID, SYNTH, REVE, SIGS, EMB, PRE
    PRE = cfg.pop("pretrain", None)
    SIGS = cfg.pop("sigs", None)
    SYNTH = int(cfg.pop("synth", 0))
    REVE = cfg.pop("reve", False)
    EMB = cfg.pop("femb", None)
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
    pre_states, ext = {}, []
    cfg_ft = cfg
    if PRE:
        import train_gru as _tg0
        assert FEAT == "v1" and not (SIGS or EMB or START or PGRID or SYNTH), "pretrain: v1 layout only"
        ext = ext_seqs(PRE, _tg0.N_STACK)
        if not PRE.get("joint"):
            cfg_pre = dict(cfg, **({"lr": PRE["lr"]} if "lr" in PRE else {}))
            cfg_ft = dict(cfg, **({"lr": PRE["ft_lr"]} if "ft_lr" in PRE else {}))
            if PRE.get("target") == "near":
                # timing-free pretraining: only "N2 within 30 / 60 / 90 / 150 / 300 s" heads, elapsed
                # time jittered; fine-tuning keeps the encoder and fits a fresh head
                cfg_pre.update(aux_bins=1.0, aux_thr=[30, 60, 90, 150, 300], aux_only=True, k_shift=200)
                cfg_ft["reinit_head"] = True
            for seed in args.seeds:
                t1 = time.time()
                pre_states[seed] = train_one(9000 + seed, ext, None, int(PRE.get("epochs", 10)),
                                             None, [], cfg_pre).state_dict()
                print(f"  pretrained seed {seed} on {len(ext)} episodes ({time.time() - t1:.0f}s)", flush=True)
    from mlib import CELL_VALUES, N_CELLS
    width = N_CELLS if lat else K
    if lat:
        values = CELL_VALUES
    oof = np.zeros((len(y), width), np.float32)
    pt = np.zeros((len(yt), width), np.float32)
    stress = os.environ.get("SLEEP_STRESS") == "1"
    policies = (False, True) if REVE else (False,)
    oof_s = {(c, f_, z): np.zeros_like(oof) for c, f_ in STRESS for z in policies} if stress else {}
    import train_gru as _tg
    aux = bool(cfg.get("aux_bins"))
    oof_a = np.zeros((len(y), len(_tg.AUX_THR)), np.float32) if aux else None
    pt_a = np.zeros((len(yt), len(_tg.AUX_THR)), np.float32) if aux else None
    t0 = time.time()
    # SLEEP_FOLDS=record: folds over recordings, participants shared (like the warm-up test set)
    folds = (KFold(5, shuffle=True, random_state=0).split(np.zeros(len(seqs))) if os.environ.get("SLEEP_FOLDS") == "record"
             else GroupKFold(5).split(np.zeros(len(seqs)), groups=subj))
    for f, (tr, te) in enumerate(folds):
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
            # synthetic crops are trimmed by construction; their first window
            # still carries a device-start DC offset, so they get the input of a
            # real trimmed recording: a draw from the fold's real trimmed logits
            real_trim = [logit(p) for i, p in zip(tr, p_tr) if not grid_tv[i]]
            rng_s = np.random.default_rng(f)
            for sq, src, stf in build.synth:
                sq[0][:, -1] = real_trim[rng_s.integers(len(real_trim))]
        trs = [train_seqs[i] for i in tr]
        tr_set = set(tr.tolist())
        trs += [sq for sq, src, stf in build.synth if src in tr_set]
        if PRE and PRE.get("joint"):
            trs += ext
        pg_te = pg_test = None
        if gated:                                   # P(on-grid) from the recording start
            mu_s, sd_s = st_tv[tr].mean(0), st_tv[tr].std(0) + 1e-6
            clf = LogisticRegression(C=0.1, max_iter=5000).fit((st_tv[tr] - mu_s) / sd_s, grid_tv[tr])
            pg_te = clf.predict_proba((st_tv[te] - mu_s) / sd_s)[:, 1]
            pg_test = clf.predict_proba((st_te - mu_s) / sd_s)[:, 1]
        for seed in args.seeds:
            m = train_one(100 * f + seed, trs, None, args.epochs, values, [], cfg_ft, init=pre_states.get(seed))
            oof += posterior(m, [seqs[i] for i in te], len(y), lat, pg_te) / len(args.seeds)
            pt += posterior(m, tseqs, len(yt), lat, pg_test) / (5 * len(args.seeds))
            if aux:
                oof_a += _tg.aux_posterior(m, [seqs[i] for i in te], len(y)) / len(args.seeds)
                pt_a += _tg.aux_posterior(m, tseqs, len(yt)) / (5 * len(args.seeds))
            for (c, f_, z), acc in oof_s.items():
                acc += posterior(m, [corrupt(seqs[i], c, f_, z) for i in te], len(y), lat, pg_te) / len(args.seeds)
    pw = 1.0 - cfg.get("alpha", 0.0)
    w_oof, b_oof, _ = score(y, decode(oof, k, values, power=pw), rec)
    w_te, b_te, _ = score(yt, decode(pt, kt, values, power=pw), rect)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / f"oof_{args.name}.npy", oof.astype(np.float32))
    np.save(args.out / f"test_{args.name}.npy", pt.astype(np.float32))
    res = {"name": args.name, "cfg": cfg, "epochs": args.epochs, "seeds": args.seeds,
           "oof_wbmae": w_oof, "test_wbmae": w_te, "oof_bmae": b_oof, "sec": time.time() - t0}
    if os.environ.get("SLEEP_FOLDS") == "record":
        res["folds"] = "record"
    if PRE:
        res["pretrain"] = PRE
    if aux:
        np.save(args.out / f"auxoof_{args.name}.npy", oof_a)
        np.save(args.out / f"auxtest_{args.name}.npy", pt_a)
    if oof_s:
        res["stress"] = {}
        for (c, f_, z), acc in oof_s.items():
            tag = f"{c}@{f_:.1f}{'_stack0' if z else ''}"
            res["stress"][tag] = score(y, decode(acc, k, values, power=pw), rec)[0]
            np.save(args.out / f"oof_{args.name}_{tag}.npy", acc.astype(np.float32))
        print("  stress:", {t: round(v, 2) for t, v in res["stress"].items()}, flush=True)
    with open(args.out / "cv_results.jsonl", "a") as fh:
        fh.write(json.dumps(res) + "\n")
    print(f"{args.name:14s} OOF W-bMAE {w_oof:6.2f} | test {w_te:6.2f} | {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
