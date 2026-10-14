"""Package a ``train_final.py`` run (several model groups) as a submission folder.

    python muse/package_ens.py --run <run dir> --out ../submissions/<name> [--groups a b ...]

Writes ``submission.py`` (``submission_ens_template.py`` with ``features.py``
inlined) and ``muse_ens.pt`` (every group's config and seed weights, feature
mean/std, class values).
"""

import argparse
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--groups", nargs="*", help="group names to include (default: all)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    norm = np.load(args.run / "norm.npz")
    files = sorted(args.run.glob("group_*.pt"))
    if args.groups:
        files = [f for f in files if f.stem[len("group_"):] in args.groups]
    groups = [torch.load(f, map_location="cpu", weights_only=True) for f in files]
    torch.save({"groups": groups, "mu": torch.as_tensor(norm["mu"]),
                "sd": torch.as_tensor(norm["sd"]), "values": torch.as_tensor(norm["values"]),
                "d_in": len(norm["mu"]), "n_classes": len(norm["values"]),
                "phase": bool(norm["phase"]) if "phase" in norm else False},
               args.out / "muse_ens.pt")
    feats = (HERE / "features.py").read_text()
    feats = feats[feats.index("import numpy as np"):].replace("import numpy as np\n", "", 1)
    tmpl = (HERE / "submission_ens_template.py").read_text()
    (args.out / "submission.py").write_text(tmpl.replace("# <<FEATURES>>", feats.strip()))
    print("packaged groups", [f.stem for f in files], "members",
          [len(g["members"]) for g in groups], "->", sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
