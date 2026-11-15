"""Package REVE-stacked (and plain) GRU groups as one v4 submission folder.

    python muse/package_v4.py --out ../submissions/<name> --reve <kaggle_out/muse_reve> \
        --trim <trim_gate.npz> --group <run>/group_<name>.pt [...]

Writes ``submission.py`` (``submission_v4_template.py`` + ``features.py``) and
``muse_v4.pt``: per group its config, seeds, input normalisation and class
edges; the REVE window model (LoRA merged, fp16), its electrode positions and
the normalisation of its log-probabilities; the trim gate.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
EDGES_FINE = np.r_[np.arange(0, 121, 5), [140, 160, 180, 200, 225, 250, 275, 300, 350, 400, 450,
                                          500, 550, 600, 700, 800, 900, 1050, 1200, 1400, 1801]]
BANK = Path.home() / "mne_data/reve_positions.json"


def merge_lora(state, scale=32 / 16):
    out = {}
    for k, v in state.items():
        if "lora_A" in k or "lora_B" in k or k.startswith("backbone.final_layer"):
            continue
        if k.endswith(".base.weight"):
            stem = k[: -len(".base.weight")]
            v = v.float() + (state[stem + ".lora_B"].float() @ state[stem + ".lora_A"].float()) * scale
            k = stem + ".weight"
        out[k] = v.half() if v.is_floating_point() else v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True, type=Path)
    ap.add_argument("--reve", type=Path)
    ap.add_argument("--trim", type=Path)
    ap.add_argument("--bank", type=Path, default=BANK, help="REVE electrode positions JSON")
    ap.add_argument("--stack-off-dead", action="store_true",
                    help="hide the stacked REVE inputs of every REVE group while a channel is dead")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups, reve_norm = [], None
    for f in args.group:
        g = torch.load(f, map_location="cpu", weights_only=True)
        n = np.load(f.parent / "norm.npz")
        assert bool(n["phase"]), "all groups must use the epoch-phase inputs"
        if "mu" not in g:                                # older runs: one v1 norm per run
            g["mu"], g["sd"] = torch.as_tensor(n["mu"]), torch.as_tensor(n["sd"])
        if "edges" not in g:
            g["edges"] = torch.as_tensor(EDGES_FINE.astype(float))
        if g["cfg"].get("reve"):
            rn = (g["reve_mu"].numpy(), g["reve_sd"].numpy())
            assert reve_norm is None or np.allclose(reve_norm[0], rn[0]), "REVE norms differ"
            reve_norm = rn
        groups.append({k: g[k] for k in ("cfg", "members", "edges", "mu", "sd")})
        print(f"{f.parent.name}/{f.stem}: {g['cfg']} seeds={len(g['members'])} inputs={len(g['mu'])}")
    ck = {"groups": groups, "phase": True}
    if args.stack_off_dead:
        ck["stack_off_dead"] = True
    if reve_norm is not None:
        state = torch.load(args.reve / "reve_full.pt", map_location="cpu", weights_only=True)
        bank = json.loads(args.bank.read_text())
        ck["reve"] = {"state": merge_lora(state), "n_classes": 21,
                      "pos": torch.tensor([bank[c] for c in ("TP9", "AF7", "AF8", "TP10")], dtype=torch.float32),
                      "mu": torch.as_tensor(reve_norm[0]), "sd": torch.as_tensor(reve_norm[1])}
    if args.trim:
        t = np.load(args.trim)
        ck["trim"] = {k: torch.as_tensor(np.asarray(t[k], float)) for k in t.files}
    torch.save(ck, args.out / "muse_v4.pt")
    feats = (HERE / "features.py").read_text()
    feats = feats[feats.index("import numpy as np"):].replace("import numpy as np\n", "", 1)
    tmpl = (HERE / "submission_v4_template.py").read_text()
    (args.out / "submission.py").write_text(tmpl.replace("# <<FEATURES>>", feats.strip()))
    print("packaged", len(groups), "groups", "+ REVE" if "reve" in ck else "", "->",
          sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
