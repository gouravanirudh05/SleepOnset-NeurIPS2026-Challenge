"""Round 6 on Kaggle (CPU): participant-grouped CV of GRU groups on the fresh REVE outputs,
with stress tests for mid-recording channel loss (``cv_gru.py`` with ``SLEEP_STRESS=1``).

Inputs (Kaggle mounts): the windows dataset (``feat_train.npy`` ...), the code dataset
(``cv_gru.py`` ... + ``post_*.npz``) and the REVE kernel output (``reve_oof_tv.npy`` ...).
They are linked into the repo layout the scripts expect (``<root>/Sleep_Onset/muse``,
``<root>/data/muse_arrays``, ``<root>/data/kaggle_out/muse_reve``); results land in
``/kaggle/working/out``. ``make_r6_kernels.py`` writes one kernel per job list (``JOBS``).
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

JOBS = [['JOINT_cls_reve', {'hidden': 128, 'emb': 96, 'reve': True, 'stack_drop': 0.5, 'p_drop': 0.3, 'pretrain': {'sets': ['boas', 'hmc', 'sedf'], 'epochs': 10, 'joint': True}}, {'SLEEP_CLASSES': 'fine'}], ['PREnight_cls_reve', {'hidden': 128, 'emb': 96, 'reve': True, 'stack_drop': 0.5, 'p_drop': 0.3, 'pretrain': {'sets': ['boas', 'hmc', 'sedf'], 'epochs': 10, 'kinds': [0]}}, {'SLEEP_CLASSES': 'fine'}]]   # [name, cfg, extra env]; filled in by make_r6_kernels.py

IN = Path("/kaggle/input")
WORK = Path("/kaggle/working")
ROOT = WORK / "root"
OUT = WORK / "out"


def find(name):
    hits = sorted(IN.rglob(name))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0].parent


def main():
    code, data = find("cv_gru.py"), find("feat_train.npy")
    reve = find("reve_oof_tv.npy") if any(cfg.get("reve") for _, cfg, _ in JOBS) else Path("/nonexistent")
    muse = ROOT / "Sleep_Onset" / "muse"
    muse.mkdir(parents=True, exist_ok=True)
    for f in code.glob("*.py"):
        shutil.copy(f, muse / f.name)
    arr = ROOT / "data" / "muse_arrays"
    arr.mkdir(parents=True, exist_ok=True)
    for f in list(data.iterdir()) + list(code.glob("post_*.npz")):
        if f.is_file():
            (arr / f.name).symlink_to(f)
    ko = ROOT / "data" / "kaggle_out" / "muse_reve"
    ko.mkdir(parents=True, exist_ok=True)
    for f in reve.glob("reve_*") if reve.exists() else []:
        (ko / f.name).symlink_to(f)
    ext = sorted(IN.rglob("boas_feat.npz"))           # external sleep-onset features (pretraining)
    if ext:
        os.environ["SLEEP_EXT"] = str(ext[0].parent)
    OUT.mkdir(exist_ok=True)
    print("inputs:", code, data, reve, ext[:1], "| cpus", os.cpu_count(), flush=True)
    for name, cfg, env in JOBS:
        e = dict(os.environ, SLEEP_PHASE="1", **env)
        if env.get("FINAL") == "1":              # train+val final group (train_final.py), 4 seeds
            cmd = [sys.executable, str(muse / "train_final.py"), "--groups", json.dumps([[name, cfg]]),
                   "--seeds", "0", "1", "2", "3", "--threads", str(os.cpu_count() or 4), "--out", str(OUT / name)]
        else:
            cmd = [sys.executable, str(muse / "cv_gru.py"), "--name", name, "--cfg", json.dumps(cfg),
                   "--threads", str(os.cpu_count() or 4), "--out", str(OUT)]
        print(">>", name, cfg, env, flush=True)
        subprocess.run(cmd, env=e, check=True)
    shutil.rmtree(ROOT)                      # keep the kernel output to the results
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
