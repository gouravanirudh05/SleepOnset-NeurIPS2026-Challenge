"""Verify, package and replay the 540-recording sd17 build (after run_sd17_540.py).

1. Every group: config identical to the shipped muse_sd17_g3_tv, 4 seeds, same
   class edges, same input / REVE normalisation (fitted on train+val in both),
   540 training recordings in its log.
2. Package with package_v5.py + trim gate v3 -> submissions/muse_sd17_g3_540/,
   check the stacked REVE source, trim gate and submission.py match the shipped
   build, zip it flat (submission.py + muse_v5.pt) with its sha256.
3. Stream-replay the ZIP (extracted fresh) and the shipped ZIP on the 40
   leaderboard recordings in parallel. The new score is in-sample: it must be
   below 36.29, it does not estimate the sealed score. Also: agreement between
   the two builds and seconds per window (60-min A100 limit).

    python muse/analysis/check_540.py [--run ../data/muse_runs/sd17_540] [--skip-replay] [--skip-ref]

Writes <run>/report_<n-rec>.md. Control: --n-rec 500 --run <500 run> --ref-preds <540 run>/replay_ref.npy
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

MUSE = Path(__file__).resolve().parents[1]
REPO = MUSE.parent
sys.path.insert(0, str(MUSE))
from mlib import load, score  # noqa: E402

RECIPE = json.loads((MUSE / "sd17_groups.json").read_text())
REF_ZIP = REPO / "submissions/muse_sd17_g3_tv.zip"
REF_LB = 36.29                                  # shipped build, streamed, leaderboard set


def maxdiff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.abs(a - b).max()) if a.shape == b.shape else float("inf")


def extract(zp, d):
    d.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        z.extractall(d)
    return d


def replay(sub, save, threads):
    cmd = [sys.executable, str(MUSE / "stream_test.py"), "--sub", str(sub), "--save", str(save),
           "--threads", str(threads)]
    return subprocess.Popen(cmd, cwd=MUSE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=REPO.parent / "data/muse_runs/sd17_540")
    ap.add_argument("--skip-replay", action="store_true")
    ap.add_argument("--skip-ref", action="store_true", help="replay only the new build")
    ap.add_argument("--n-rec", type=int, default=540, choices=[500, 540],
                    help="500: control run (run_sd17_540 --without-test), scored out-of-sample on the 40")
    ap.add_argument("--name", default=None, help="package name (default muse_sd17_g3_<n-rec>)")
    ap.add_argument("--ref-preds", type=Path, help="saved shipped-build replay to compare with (instead of replaying it)")
    args = ap.parse_args()
    run, rep, fails, checks = args.run, [], [], []
    NAME = args.name or f"muse_sd17_g3_{args.n_rec}"

    def check(ok, msg):
        checks.append(f"- {'OK  ' if ok else 'FAIL'} {msg}")
        if not ok:
            fails.append(msg)

    ref_dir = extract(REF_ZIP, run / "ref_sd17_g3_tv")
    ref = torch.load(ref_dir / "muse_v5.pt", map_location="cpu", weights_only=True)
    rsrc = ref["stack"]["muse_reve/reve"]

    # ---------------------------------------------------------------- 1. groups
    rep += [f"# {args.n_rec}-recording sd17 build", "", "## Groups", "",
            "| # | group | seeds | min/seed | test W-bMAE (40) | max |Δmu| vs shipped |",
            "|---|---|---|---|---|---|"]
    rows, files, notes = [], [], []
    for i, g in enumerate(RECIPE):
        d = run / f"g{i:02d}_{g['name']}"
        f = d / f"group_{g['name']}.pt"
        if not f.exists():
            check(False, f"group {i} {g['name']}: missing {f}")
            continue
        files.append(f)
        G = torch.load(f, map_location="cpu", weights_only=True)
        R = ref["groups"][i]
        logf = run / f"g{i:02d}_{g['name']}.log"
        log = logf.read_text() if logf.exists() else ""
        secs = [int(s) for s in re.findall(r"seed \d+ \((\d+)s\)", log)]
        n540 = f"{g['name']}: {args.n_rec} training recordings" in log
        summ = json.loads((d / "summary.json").read_text())["groups"][0]["test_wbmae"]
        dmu = max(maxdiff(G["mu"], R["mu"]), maxdiff(G["sd"], R["sd"]))
        bad = []
        if G["cfg"] != R["cfg"] or G["cfg"] != g["cfg"]:
            bad.append("cfg differs")
        if len(G["members"]) != 4:
            bad.append(f"{len(G['members'])} seeds")
        if maxdiff(G["edges"], R["edges"]) > 1e-9:
            bad.append("class edges differ")
        if [tuple(v.shape) for v in G["members"][0].values()] != [tuple(v.shape) for v in R["members"][0].values()]:
            bad.append("parameter shapes differ")
        if dmu > 1e-3 * max(1.0, float(np.abs(R["mu"].numpy()).max())):
            bad.append(f"input norm differs ({dmu:.2e})")
        if "reve_mu" in G and max(maxdiff(G["reve_mu"], rsrc["mu"]), maxdiff(G["reve_sd"], rsrc["sd"])) > 1e-4:
            bad.append("REVE norm differs")
        if "training recordings" not in log:   # g07/g08: trained with --with-test before the count line existed
            notes.append(f"- NOTE group {i:02d} {g['name']}: log predates the recording-count line (earlier --with-test run)")
        elif not n540:
            bad.append(f"log does not show {args.n_rec} training recordings")
        check(not bad, f"group {i:02d} {g['name']}" + (": " + ", ".join(bad) if bad else ""))
        rows.append(f"| {i} | {g['name']} | {len(G['members'])} | "
                    f"{np.mean(secs) / 60 if secs else float('nan'):.1f} | {summ:.2f} | {dmu:.1e} |")
    rep += rows + [""] + notes + ([""] if notes else [])

    # ------------------------------------------------------------- 2. package
    sub = REPO / "submissions" / NAME
    zp = REPO / "submissions" / f"{NAME}.zip"
    if len(files) == len(RECIPE):
        cmd = [sys.executable, str(MUSE / "package_v5.py"), "--out", str(sub),
               "--trim", str(MUSE / "gates/trim_gate_v3.npz")]
        for f in files:
            cmd += ["--group", str(f)]
        pk = subprocess.run(cmd, cwd=MUSE, capture_output=True, text=True)
        check(pk.returncode == 0, "package_v5" + ("" if pk.returncode == 0 else ":\n" + pk.stderr[-2000:]))
        if pk.returncode == 0:
            new = torch.load(sub / "muse_v5.pt", map_location="cpu", weights_only=True)
            nsrc = new["stack"]["muse_reve/reve"]
            dstate = max(maxdiff(nsrc["state"][k].float(), rsrc["state"][k].float()) for k in rsrc["state"])
            check(set(nsrc["state"]) == set(rsrc["state"]) and dstate == 0,
                  f"stacked REVE weights identical to shipped (max |Δ| {dstate:.1e})")
            check(maxdiff(nsrc["mu"], rsrc["mu"]) < 1e-4, "REVE log-prob normalisation identical")
            check(all(maxdiff(new["trim"][k], ref["trim"][k]) < 1e-9 for k in ref["trim"]), "trim gate v3 identical")
            same_py = (sub / "submission.py").read_text() == (ref_dir / "submission.py").read_text()
            check(same_py, "submission.py identical to shipped" + ("" if same_py else " (template changed: review the diff)"))
            with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
                for p in ("submission.py", "muse_v5.pt"):
                    z.write(sub / p, p)
            sha = hashlib.sha256(zp.read_bytes()).hexdigest()
            rep += ["## Package", "", f"`{zp.relative_to(REPO)}` ({zp.stat().st_size / 1e6:.1f} MB), "
                    f"sha256 `{sha}`", ""]
    else:
        check(False, f"only {len(files)}/{len(RECIPE)} groups trained: not packaged")

    # -------------------------------------------------------------- 3. replay
    if not args.skip_replay and zp.exists():
        new_dir = extract(zp, run / f"{NAME}_from_zip")
        skip_ref = args.skip_ref or args.ref_preds is not None
        jobs = {"new": replay(new_dir, run / "replay_new.npy", 8 if skip_ref else 4)}
        if not skip_ref:
            jobs["ref"] = replay(ref_dir, run / "replay_ref.npy", 4)
        outs = {k: p.communicate()[0] for k, p in jobs.items()}
        res = {}
        for k, o in outs.items():
            m = re.search(r"(\d+) windows: W-bMAE ([\d.]+) \((\d+)s\)", o)
            check(m is not None, f"replay {k} ran" + ("" if m else ":\n" + o[-2000:]))
            if m:
                res[k] = (int(m[1]), float(m[2]), int(m[3]))
        rep += ["## Replay on the 40 leaderboard recordings", ""]
        if "new" in res:
            n, w, s = res["new"]
            kind = "in-sample" if args.n_rec == 540 else "OUT-OF-SAMPLE, comparable with the shipped build"
            rep.append(f"- new build: W-bMAE **{w:.3f}** ({kind}), {s / n:.3f} s/window on this CPU "
                       f"({n} windows, {s / 60:.0f} min)")
            if args.n_rec == 540:
                check(w < REF_LB, f"in-sample score {w:.2f} below the shipped {REF_LB} (a broken build would not be)")
            else:
                check(w - REF_LB < 0.2, f"this machine reproduces the shipped build: {w:.2f} vs {REF_LB} "
                      f"(Δ {w - REF_LB:+.2f}; > +0.2 means this machine trains worse models)")
        if "ref" in res:
            n, w, s = res["ref"]
            rep.append(f"- shipped muse_sd17_g3_tv: W-bMAE {w:.3f}, {s / n:.3f} s/window (same run, same load)")
            check(abs(w - REF_LB) < 0.02, f"shipped build replays at {REF_LB} ({w:.3f})")
        ref_preds = args.ref_preds or run / "replay_ref.npy"
        if "new" in res and ref_preds.exists():
            pn, pr = np.load(run / "replay_new.npy"), np.load(ref_preds)
            d = load("test")
            recs = [np.full(int(n), i) for i, n in enumerate(d["rec_n"])]
            y = np.minimum(d["y"][:len(pn)], 600.0)
            rec = np.concatenate(recs)[:len(pn)]
            edges = np.array([0, 40, 90, 300, 600.01])
            same_bin = np.mean(np.digitize(pn, edges) == np.digitize(pr, edges))
            rep += [f"- new vs shipped predictions: mean |Δ| {np.abs(pn - pr).mean():.1f} s, "
                    f"corr {np.corrcoef(pn, pr)[0, 1]:.3f}, same metric bin {same_bin:.1%}",
                    f"- per-recording W-bMAE change (new − shipped): median "
                    f"{np.median([score(y[rec == i], pn[rec == i], rec[rec == i])[0] - score(y[rec == i], pr[rec == i], rec[rec == i])[0] for i in np.unique(rec)]):+.2f}",
                    ] + ([f"- slowdown vs shipped: {(res['new'][2] / res['new'][0]) / (res['ref'][2] / res['ref'][0]):.2f}x "
                          "(same architecture, so this should be ~1.00x; A100 fit carries over from the shipped build)"]
                         if "ref" in res else [])
        rep.append("")

    rep[1:1] = ["", f"**Verdict: {'PASS' if not fails else 'FAIL (' + str(len(fails)) + ' checks)'}**", ""]
    rep += ["## Checks", ""] + checks + ["", "Caveat: trained on this machine, which reproduced the lattice config but ran the post-N2 and",
            "2-layer configs 1.5-2.3 worse in CV than the reference machine. No held-out data is left to",
            "measure the 540 build; the replay only shows it is intact."]
    text = "\n".join(rep) + "\n"
    (run / f"report_{args.n_rec}.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
