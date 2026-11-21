"""Train the 17 groups of muse_sd17_g3_tv on all 540 recordings (sealed final).

Reads the recipe from ``muse/sd17_groups.json`` (configs copied verbatim from the
shipped ``muse_v5.pt``) and runs ``train_final.py --with-test`` once per group,
each in its own process with that group's ``SLEEP_*`` variables (class edges are
fixed at import time). Resumable: a group whose ``group_<name>.pt`` exists is
skipped. A group that does not report 540 training recordings is killed.
``--without-test`` (with another ``--out``) is the control: the same recipe on
the 500 train+val recordings, comparable with the shipped build on the 40.

    python muse/run_sd17_540.py [--out ../data/muse_runs/sd17_540] [--workers 2] [--threads 4]

Progress: ``<out>/status.txt``; per-group logs ``<out>/gNN_<name>.log``.
Keeps Windows from sleeping while it runs.
"""

import argparse
import ctypes
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECIPE = json.loads((HERE / (sys.argv[sys.argv.index("--recipe") + 1] if "--recipe" in sys.argv
                                else "sd17_groups.json")).read_text())
LOCK = threading.Lock()
STATE = {}


def keep_awake():
    if sys.platform == "win32":     # ES_CONTINUOUS | ES_SYSTEM_REQUIRED, released on exit
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def write_status(out, t0):
    with LOCK:
        lines = [f"started {time.strftime('%Y-%m-%d %H:%M', time.localtime(t0))}, "
                 f"elapsed {(time.time() - t0) / 3600:.2f} h"]
        lines += [f"{i:02d} {RECIPE[i]['name']:<22} {STATE[i]}" for i in sorted(STATE)]
        (out / "status.txt").write_text("\n".join(lines) + "\n")


def run_group(i, args, t0):
    g = RECIPE[i]
    name, d = g["name"], args.out / f"g{i:02d}_{g['name']}"
    if (d / f"group_{name}.pt").exists():
        STATE[i] = "done (existing)"
        write_status(args.out, t0)
        return True
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLEEP_")}
    env.update(g["env"], PYTHONUNBUFFERED="1")
    cmd = [sys.executable, str(HERE / "train_final.py"), "--out", str(d),
           *([] if args.without_test else ["--with-test"]),
           "--groups", json.dumps([[name, g["cfg"]]]), "--seeds", "0", "1", "2", "3",
           "--threads", str(args.threads)]
    STATE[i] = "running"
    write_status(args.out, t0)
    ts, seeds, ok_n = time.time(), 0, False
    with open(args.out / f"g{i:02d}_{name}.log", "w") as log:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, cwd=HERE)
        for line in p.stdout:
            log.write(line)
            log.flush()
            if "training recordings" in line:
                ok_n = line.split(":")[1].split()[0] == ("500" if args.without_test else "540")
                if not ok_n:
                    p.kill()
                    STATE[i] = f"FAILED: {line.strip()}"
            elif " seed " in line:
                seeds += 1
                STATE[i] = f"running, {seeds}/4 seeds, {(time.time() - ts) / 60:.0f} min"
                write_status(args.out, t0)
        rc = p.wait()
    ok = rc == 0 and ok_n and (d / f"group_{name}.pt").exists()
    if ok:
        STATE[i] = f"done, {(time.time() - ts) / 60:.0f} min"
    elif not STATE[i].startswith("FAILED"):
        STATE[i] = f"FAILED (exit {rc}), see log"
    write_status(args.out, t0)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE.parents[1] / "data/muse_runs/sd17_540")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--without-test", action="store_true",
                    help="control run: same recipe on the 500 train+val recordings only")
    ap.add_argument("--recipe", default="sd17_groups.json", help="recipe JSON in muse/ (e.g. sdc_groups.json)")
    ap.add_argument("--only", type=int, nargs="+", help="group indices (default: all 17)")
    args = ap.parse_args()
    args.out = args.out.resolve()        # groups run with cwd=muse/: never pass a relative path
    args.out.mkdir(parents=True, exist_ok=True)
    keep_awake()
    t0 = time.time()
    todo = args.only or list(range(len(RECIPE)))
    for i in todo:
        STATE[i] = "queued"
    write_status(args.out, t0)
    with ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(lambda i: run_group(i, args, t0), todo))
    with LOCK:
        (args.out / "status.txt").open("a").write(
            f"FINISHED {time.strftime('%Y-%m-%d %H:%M')}: {sum(res)}/{len(res)} groups ok\n")
    sys.exit(0 if all(res) else 1)


if __name__ == "__main__":
    main()
