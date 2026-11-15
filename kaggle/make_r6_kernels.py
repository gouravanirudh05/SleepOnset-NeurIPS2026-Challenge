"""Write the round-6 Kaggle kernels (one folder per job list) from ``muse_r6_cv.py``.

Arm A = Gourav's round-5 recipe (stack_drop 0.5, p_drop 0.3 on REVE groups).
Arm B = arm A + channel losses that start mid-recording (p_mid 0.5) and, on REVE
groups, the stacked inputs hidden over the lost span (stack_on_loss).

    python kaggle/make_r6_kernels.py --owner subhashh
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = {"hidden": 128, "emb": 96, "reve": True, "stack_drop": 0.5, "p_drop": 0.3}
B = {"p_mid": 0.5, "stack_on_loss": True}
FINE = {"SLEEP_CLASSES": "fine", "SLEEP_STRESS": "1"}
COARSE = {"SLEEP_STRESS": "1"}
KERNELS = {
    "a": [["A_cls_reve", R, FINE], ["B_cls_reve", {**R, **B}, FINE]],
    "b": [["A_cls_reve_dev", {**R, "dev": True}, FINE], ["B_cls_reve_dev", {**R, "dev": True, **B}, FINE]],
    "c": [["A_lat_reve", {**R, "head": "lattice"}, COARSE], ["B_lat_reve", {**R, "head": "lattice", **B}, COARSE]],
    "d": [["A_lat", {"hidden": 128, "emb": 96, "head": "lattice"}, COARSE],
          ["B_lat", {"hidden": 128, "emb": 96, "head": "lattice", "p_mid": 0.5}, COARSE]],
    "e": [["SEEN_cls_reve", R, {"SLEEP_CLASSES": "fine", "SLEEP_FOLDS": "record"}]],
    # remaining groups of the 9-group round-5 recipe, for its OOF ensemble
    "f": [["A_cls_reve_drop04", {**R, "drop": 0.4}, FINE], ["A_lat_reve_drop04", {**R, "head": "lattice", "drop": 0.4}, COARSE]],
    "g": [["A_cls_postextra", {"hidden": 128, "emb": 96, "post": "extra"}, FINE],
          ["A_cls_l2", {"hidden": 128, "emb": 96, "layers": 2}, FINE]],
    # reproducibility diagnosis vs the README (round 4: 38.67; + stack_drop 0.5: 37.87)
    "h": [["R4_cls_reve", {"hidden": 128, "emb": 96, "reve": True}, {"SLEEP_CLASSES": "fine"}],
          ["SD_cls_reve", {"hidden": 128, "emb": 96, "reve": True, "stack_drop": 0.5}, {"SLEEP_CLASSES": "fine"}]],
}
    # boundary heads: "remaining < 40 / 90 / 300 / 600 s" next to the main head (paired with A_*)
KERNELS.update({
    "i": [["AUX05_cls_reve", {**R, "aux_bins": 0.5}, {"SLEEP_CLASSES": "fine"}],
          ["AUX1_cls_reve", {**R, "aux_bins": 1.0}, {"SLEEP_CLASSES": "fine"}]],
    "j": [["AUX05_lat_reve", {**R, "head": "lattice", "aux_bins": 0.5}, {}],
          ["AUX1_lat_reve", {**R, "head": "lattice", "aux_bins": 1.0}, {}]],
})
# step 1, local sealed-style score: participant folds for the muse_reve_tv recipe (plain REVE stacking),
# and record folds (seen proxy) for both builds' groups
V = {"hidden": 128, "emb": 96, "reve": True}
H = {"hidden": 128, "emb": 96}
F_ = {"SLEEP_CLASSES": "fine"}
RF = {"SLEEP_CLASSES": "fine", "SLEEP_FOLDS": "record"}
RC = {"SLEEP_FOLDS": "record"}
KERNELS.update({
    "k": [["V_cls_reve_dev", {**V, "dev": True}, F_], ["V_cls_reve_drop04", {**V, "drop": 0.4}, F_]],
    "l": [["V_lat_reve", {**V, "head": "lattice"}, {}], ["V_lat_reve_drop04", {**V, "head": "lattice", "drop": 0.4}, {}]],
    "m": [["S5_cls_reve_dev", {**R, "dev": True}, RF], ["S5_cls_reve_drop04", {**R, "drop": 0.4}, RF]],
    "n": [["S5_lat_reve", {**R, "head": "lattice"}, RC], ["S5_lat_reve_drop04", {**R, "head": "lattice", "drop": 0.4}, RC]],
    "o": [["S_cls_postextra", {**H, "post": "extra"}, RF], ["S_cls_l2", {**H, "layers": 2}, RF]],
    "p": [["S_lat", {**H, "head": "lattice"}, RC], ["SV_cls_reve", V, RF]],
    "q": [["SV_cls_reve_dev", {**V, "dev": True}, RF], ["SV_cls_reve_drop04", {**V, "drop": 0.4}, RF]],
    "r": [["SV_lat_reve", {**V, "head": "lattice"}, RC], ["SV_lat_reve_drop04", {**V, "head": "lattice", "drop": 0.4}, RC]],
})
# external pretraining (BOAS + HMC + Sleep-EDF onset episodes), round-5 recipe, paired with A_*
P = {"sets": ["boas", "hmc", "sedf"], "epochs": 10}
KERNELS.update({
    "s": [["PRE_cls_reve", {**R, "pretrain": P}, F_], ["PREft_cls_reve", {**R, "pretrain": {**P, "ft_lr": 1e-3}}, F_]],
    "t": [["JOINT_cls_reve", {**R, "pretrain": {**P, "joint": True}}, F_],
          ["PREnight_cls_reve", {**R, "pretrain": {**P, "kinds": [0]}}, F_]],
    "u": [["PRE_lat_reve", {**R, "head": "lattice", "pretrain": P}, {}], ["PRE_lat", {**H, "head": "lattice", "pretrain": P}, {}]],
})
# timing-free pretraining: near-term "N2 within 30..300 s" heads, jittered elapsed time, fresh head
PN = {**P, "target": "near"}
KERNELS.update({
    "v": [["NEAR_cls_reve", {**R, "pretrain": PN}, F_], ["NEAR_lat_reve", {**R, "head": "lattice", "pretrain": PN}, {}]],
    "va": [["NEAR_lat", {**H, "head": "lattice", "pretrain": PN}, {}],
           ["NEARft_cls_reve", {**R, "pretrain": {**PN, "ft_lr": 1e-3}}, F_]],
})
# larger GRU, with and without pretraining (does pretraining let a bigger model pay off?)
BIG = {**R, "hidden": 256, "emb": 192, "drop": 0.4}
KERNELS.update({
    "bg1": [["BIG_cls_reve", BIG, F_], ["BIGNEAR_cls_reve", {**BIG, "pretrain": PN}, F_]],
    "bg2": [["BIG_lat_reve", {**BIG, "head": "lattice"}, {}],
            ["BIGNEAR_lat_reve", {**BIG, "head": "lattice", "pretrain": PN}, {}]],
    "bg3": [["BIGJOINT_lat_reve", {**BIG, "head": "lattice", "pretrain": {**P, "joint": True}}, {}]],
    "bg4": [["BIG2_lat_reve", {**BIG, "head": "lattice", "layers": 2}, {}],
            ["BIG2NEAR_lat_reve", {**BIG, "head": "lattice", "layers": 2, "pretrain": PN}, {}]],
})
# BIGJOINT_lat_reve helps as an ensemble member (unseen half -0.49 [-0.97, -0.13]): seen half and a seed replicate
BJ = {**BIG, "head": "lattice", "pretrain": {**P, "joint": True}}
KERNELS.update({
    "bj1": [["SBIGJOINT_lat_reve", BJ, {"SLEEP_FOLDS": "record"}]],
    "bj2": [["BIGJOINT_lat_reve_s23", BJ, {"SEEDS": "2 3"}]],
})
GPU = {"z", "w", "p", "q", "r"}   # Kaggle allows 5 concurrent CPU sessions
FIN_F = {"SLEEP_CLASSES": "fine", "FINAL": "1"}
FIN_C = {"FINAL": "1"}
KERNELS.update({   # final train+val groups of the round-5 recipe (fresh REVE)
    "x": [["cls_reve", R, FIN_F], ["cls_reve_so4", {**R, "seed_offset": 4}, FIN_F]],
    "y": [["cls_reve_dev", {**R, "dev": True}, FIN_F], ["cls_reve_drop04", {**R, "drop": 0.4}, FIN_F]],
    "z": [["lat_reve", {**R, "head": "lattice"}, FIN_C], ["lat_reve_drop04", {**R, "head": "lattice", "drop": 0.4}, FIN_C]],
    "w": [["cls_postextra", {"hidden": 128, "emb": 96, "post": "extra"}, FIN_F],
          ["cls_l2", {"hidden": 128, "emb": 96, "layers": 2}, FIN_F], ["lat", {"hidden": 128, "emb": 96, "head": "lattice"}, FIN_C]],
})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", required=True)
    ap.add_argument("--only", default="", help="comma-separated kernel tags, e.g. k,l,va")
    args = ap.parse_args()
    src = (HERE / "muse_r6_cv.py").read_text()
    for tag, jobs in KERNELS.items():
        if args.only and tag not in args.only.split(","):
            continue
        d = HERE / f"sleep-onset-muse-r6{tag}"
        d.mkdir(exist_ok=True)
        (d / "train.py").write_text(src.replace("JOBS = []", "JOBS = " + repr(jobs), 1))   # Python literal
        meta = {"id": f"{args.owner}/sleep-onset-muse-r6{tag}", "title": f"sleep-onset-muse-r6{tag}",
                "code_file": "train.py", "language": "python", "kernel_type": "script",
                "is_private": "true", "enable_gpu": "true" if tag in GPU else "false", "enable_tpu": "false", "enable_internet": "false",
                "dataset_sources": [f"{args.owner}/sleep-onset-muse-windows", f"{args.owner}/sleep-onset-muse-code"]
                                   + ([f"{args.owner}/sleep-onset-external"] if any(cfg.get("pretrain") for _, cfg, _ in jobs) else []),
                "competition_sources": [],
                "kernel_sources": ([f"{args.owner}/sleep-onset-muse-reve"]
                                   if any(cfg.get("reve") for _, cfg, _ in jobs) else []),
                "model_sources": []}
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        print(d.name, [j[0] for j in jobs])


if __name__ == "__main__":
    main()
