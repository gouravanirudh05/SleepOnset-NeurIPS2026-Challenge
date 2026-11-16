"""Package GRU groups with any stacked per-window networks as one v5 submission folder.

    python muse/package_v5.py --out ../submissions/<name> --trim <trim_gate.npz> \
        --group <run>/group_<name>.pt [...]

A group's ``reve`` config lists its stacked sources (``True`` = per-window
REVE ``muse_reve/reve``); each source ``<subdir>/<prefix>`` is read from
``data/kaggle_out``: ``reve`` -> ``reve_full.pt`` (window classifier),
``ctx_<enc>`` -> ``ctx_<enc>_full.pt`` and ``ctx_<enc>_meta.json`` (context
model). Writes ``submission.py`` (``submission_v5_template.py`` +
``features.py`` + ``stack_nets.py``) and ``muse_v5.pt``: per group its config,
seeds, input normalisation and class edges; per source its weights (LoRA
merged, fp16), REVE electrode positions and the normalisation of its
log-probabilities; the trim gate.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from package_v4 import BANK, EDGES_FINE, merge_lora

HERE = Path(__file__).resolve().parent
KOUT = HERE.parents[1] / "data/kaggle_out"
N_CLASSES = 21


def stack_sources(cfg):
    r = cfg.get("reve", False)
    return ["muse_reve/reve"] if r is True else list(r or [])


def n_classes_of(src):
    sub, prefix = src.split("/")
    return int(np.load(KOUT / sub / f"{prefix}_oof_tv.npy", mmap_mode="r").shape[1])


def load_source(src, mu, sd):
    sub, prefix = src.split("/")
    d = KOUT / sub
    pos = torch.tensor([json.loads(BANK.read_text())[c] for c in ("TP9", "AF7", "AF8", "TP10")],
                       dtype=torch.float32)
    if prefix.startswith("ctx_"):
        meta = json.loads((d / f"{prefix}_meta.json").read_text())
        state = torch.load(d / f"{prefix}_full.pt", map_location="cpu", weights_only=True)
        s = {"kind": "ctx", "enc": meta["enc"], "L": int(meta["L"]), "state": merge_lora(state)}
        if meta["enc"] == "reve":
            s["pos"] = pos
    else:
        state = torch.load(d / f"{prefix}_full.pt", map_location="cpu", weights_only=True)
        s = {"kind": "win", "L": 1, "state": merge_lora(state), "pos": pos}
        meta_f = d / f"{prefix}_meta.json"
        meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
        if int(meta.get("embed_dim", 512)) != 512:            # REVE-large
            s["arch"] = {"embed_dim": int(meta["embed_dim"]), "heads": 19, "freqs": 5}
    s.update(n_classes=len(mu), mu=torch.as_tensor(mu), sd=torch.as_tensor(sd))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True, type=Path)
    ap.add_argument("--trim", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups, norms = [], {}
    for f in args.group:
        g = torch.load(f, map_location="cpu", weights_only=True)
        n = np.load(f.parent / "norm.npz")
        assert bool(n["phase"]), "all groups must use the epoch-phase inputs"
        if "mu" not in g:                                # older runs: one v1 norm per run
            g["mu"], g["sd"] = torch.as_tensor(n["mu"]), torch.as_tensor(n["sd"])
        if "edges" not in g:
            g["edges"] = torch.as_tensor(EDGES_FINE.astype(float))
        srcs = stack_sources(g["cfg"])
        if srcs:
            rmu, rsd = g["reve_mu"].numpy(), g["reve_sd"].numpy()
            widths = [n_classes_of(src) for src in srcs]
            assert len(rmu) == sum(widths)
            starts = np.r_[0, np.cumsum(widths)]
            for j, src in enumerate(srcs):
                part = (rmu[starts[j]:starts[j + 1]], rsd[starts[j]:starts[j + 1]])
                assert src not in norms or np.allclose(norms[src][0], part[0]), f"{src} norms differ"
                norms[src] = part
        groups.append({k: g[k] for k in ("cfg", "members", "edges", "mu", "sd")})
        print(f"{f.parent.name}/{f.stem}: {g['cfg']} seeds={len(g['members'])} inputs={len(g['mu'])}")
    ck = {"groups": groups, "phase": True,
          "stack": {src: load_source(src, *norms[src]) for src in norms}}
    if args.trim:
        t = np.load(args.trim)
        ck["trim"] = {k: torch.as_tensor(np.asarray(t[k], float)) for k in t.files}
    torch.save(ck, args.out / "muse_v5.pt")
    feats = (HERE / "features.py").read_text()
    feats = feats[feats.index("import numpy as np"):].replace("import numpy as np\n", "", 1)
    nets = (HERE / "stack_nets.py").read_text()
    nets = nets[nets.index("# ------------------------------------------------------------ REVE encoder"):]
    tmpl = (HERE / "submission_v5_template.py").read_text()
    tmpl = tmpl.replace("# <<FEATURES>>", feats.strip()).replace("# <<STACK>>", nets.strip())
    (args.out / "submission.py").write_text(tmpl)
    print("packaged", len(groups), "groups + stacked", sorted(ck["stack"]), "->",
          sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
