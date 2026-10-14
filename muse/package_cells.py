"""Package class-head and lattice-head groups (one or more ``train_final.py``
runs) as one cell-grid submission (``submission_cells_template.py``).

    python muse/package_cells.py --out ../submissions/<name> --group <run dir>/group_<name>.pt [...]
"""

import argparse
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EDGES_FINE = np.r_[np.arange(0, 121, 5), [140, 160, 180, 200, 225, 250, 275, 300, 350, 400, 450,
                                          500, 550, 600, 700, 800, 900, 1050, 1200, 1400, 1801]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True, type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trim", type=Path, help="trim_gate.npz (soft gating of trimmed recordings)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups, norm, phase = [], None, None
    for f in args.group:
        g = torch.load(f, map_location="cpu", weights_only=True)
        n = np.load(f.parent / "norm.npz")
        if norm is None:
            norm = n
        assert np.allclose(norm["mu"], n["mu"]) and np.allclose(norm["sd"], n["sd"]), "feature norms differ"
        ph = bool(n["phase"]) if "phase" in n else False
        assert phase is None or phase == ph, "phase setting differs"
        phase = ph
        if "edges" not in g:                       # class-head runs saved before edges were stored
            assert len(n["values"]) == len(EDGES_FINE) - 1
            g["edges"] = torch.as_tensor(EDGES_FINE.astype(float))
        groups.append(g)
        print(f"{f.stem}: {g['cfg']} members={len(g['members'])} classes={len(g['edges']) - 1}")
    ck = {"groups": groups, "mu": torch.as_tensor(norm["mu"]), "sd": torch.as_tensor(norm["sd"]),
          "d_in": len(norm["mu"]), "phase": phase}
    if args.trim:
        t = np.load(args.trim)
        ck["trim"] = {k: torch.as_tensor(np.asarray(t[k], float)) for k in t.files}
    torch.save(ck, args.out / "muse_ens.pt")
    feats = (HERE / "features.py").read_text()
    feats = feats[feats.index("import numpy as np"):].replace("import numpy as np\n", "", 1)
    tmpl = (HERE / "submission_cells_template.py").read_text()
    (args.out / "submission.py").write_text(tmpl.replace("# <<FEATURES>>", feats.strip()))
    print("packaged", len(groups), "groups ->", sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
