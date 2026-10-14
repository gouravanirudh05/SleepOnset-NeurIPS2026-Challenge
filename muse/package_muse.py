"""Package a ``train_gru.py`` run as a Codabench submission folder.

    python muse/package_muse.py --run <run dir> --out ../submissions/<name>

Writes ``submission.py`` (``submission_template.py`` with ``features.py``
inlined, so inference features are byte-identical to training) and
``muse_gru.pt`` (every seed's GRU weights, feature mean/std, class values).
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
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--emb", type=int, default=64)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    norm = np.load(args.run / "norm.npz")
    members = [torch.load(p, map_location="cpu", weights_only=True)
               for p in sorted(args.run.glob("gru_s*.pt"))]
    torch.save({"members": members,
                "mu": torch.as_tensor(norm["mu"]), "sd": torch.as_tensor(norm["sd"]),
                "values": torch.as_tensor(norm["values"]),
                "d_in": len(norm["mu"]), "n_classes": len(norm["values"]),
                "hidden": int(norm["hidden"]) if "hidden" in norm else args.hidden,
                "emb": int(norm["emb"]) if "emb" in norm else args.emb}, args.out / "muse_gru.pt")
    feats = (HERE / "features.py").read_text()
    feats = feats[feats.index("import numpy as np"):].replace("import numpy as np\n", "", 1)
    tmpl = (HERE / "submission_template.py").read_text()
    assert "# <<FEATURES>>" in tmpl
    (args.out / "submission.py").write_text(tmpl.replace("# <<FEATURES>>", feats.strip()))
    print("packaged", len(members), "members ->", sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
