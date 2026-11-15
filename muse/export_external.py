"""Export sleep-onset episodes from public sleep datasets in the Muse array format.

Each recording is downloaded, mapped onto the four Muse slots (TP9, AF7, AF8, TP10; Muse measures
each against Fpz), high-passed at 0.1 Hz, resampled to 128 Hz, cut into episodes, then deleted.

Episodes (``rec_kind``):
    0  night onset: lights-off (or recording start) to the first N2 epoch, like a Muse recording
    1  re-onset: a run of >= 4 wake epochs after the night onset to the next N2 epoch, with only
       W/N1 in between (elapsed time then counts from the start of the wake run)

Channel mapping (approximate; the Muse derivations are X - Fpz):
    BOAS     dry headband HB_1 ~ AF7-M1, HB_2 ~ AF8-M1:  TP9 = TP10 = -(HB_1 + HB_2) / 2,
             AF7 = (HB_1 - HB_2) / 2 = -AF8
    HMC      TP9 = -(F4-M1), TP10 = -(E2-M2), AF7 = ((E1-M2) - (E2-M2)) / 2 = -AF8
    SEDF     TP9 = TP10 = -(Fpz-Cz), AF7 = EOG horizontal / 2 = -AF8   (R&K stage 2 taken as N2)

Writes ``<out>/<dataset>.npz`` with sig (4, S) float16 uV, rec_off, rec_n, rec_subject, rec_kind,
rec_lat (s), rec_dup (TP10 copies TP9), y (seconds to N2, capped 600) and stage (per window; 0 W,
1 N1, 9 other), plus ``<dataset>_episodes.csv``.

    python muse/export_external.py --dataset boas --out ../data/external [--limit 3]
"""

import argparse
import csv
import datetime as dt
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import mne
import numpy as np

mne.set_log_level("ERROR")
FS, WIN, EPOCH = 128, 5.0, 30.0
S3_OPENNEURO = "https://s3.amazonaws.com/openneuro.org"
S3_PHYSIONET = "https://physionet-open.s3.amazonaws.com"
W, N1, N2, OTHER = 0, 1, 2, 9


def s3_list(base, prefix):
    keys, token = [], None
    while True:
        url = f"{base}?list-type=2&prefix={prefix}" + (f"&continuation-token={urllib.parse.quote(token)}" if token else "")
        x = urllib.request.urlopen(url, timeout=120).read().decode()
        keys += re.findall(r"<Key>(.*?)</Key>", x)
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", x)
        if not m:
            return keys
        token = m.group(1)


def fetch(url, dst, tries=12):
    """Download with backoff (about 30 min in all), so a dropped network does not end the run;
    a 404 is raised at once."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=300) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            return dst
        except urllib.error.HTTPError as e:
            if e.code == 404 or attempt == tries - 1:
                raise
        except OSError:
            if attempt == tries - 1:
                raise
        time.sleep(min(10 * 2 ** attempt, 300))


def prep(x, fs):
    """(C, T) uV -> 0.1 Hz high-pass, 128 Hz."""
    x = mne.filter.filter_data(x.astype(np.float64), fs, 0.1, None, verbose=False)
    return mne.filter.resample(x, up=FS, down=fs, verbose=False) if fs != FS else x


def episodes(stages, t0):
    """stages: per 30-s epoch codes (W/N1/N2/OTHER for N3, REM, artefact); epoch i starts at i*30 s.
    t0: night start in seconds. Returns [(start_s, n2_onset_s, kind)]."""
    out = []
    i0 = int(np.ceil(t0 / EPOCH - 1e-9))
    n2 = [i for i in range(i0, len(stages)) if stages[i] == N2]
    if not n2:
        return out
    first = n2[0]
    if stages[i0] == W and all(s in (W, N1) for s in stages[i0:first]):
        out.append((t0, first * EPOCH, 0))
    i = first + 1
    while i < len(stages):
        if stages[i] == W:
            j = i
            while j < len(stages) and stages[j] == W:
                j += 1
            k = j
            while k < len(stages) and stages[k] in (W, N1):
                k += 1
            if j - i >= 4 and k < len(stages) and stages[k] == N2:
                out.append((i * EPOCH, k * EPOCH, 1))
            i = k
        else:
            i += 1
    return out


def cut(sig, stages, t0, subj, rid, dup, acc):
    for s0, s1, kind in episodes(stages, t0):
        lat = s1 - s0
        if lat < 90 or lat > (3600 if kind == 0 else 1800):
            continue
        n = int(lat // WIN)
        a = int(round(s0 * FS))
        seg = sig[:, a:a + n * int(WIN * FS)]
        if seg.shape[1] < n * int(WIN * FS) or not np.isfinite(seg).all():
            continue
        tw = s0 + WIN * np.arange(1, n + 1)                       # window end times
        acc["sig"].append(seg.astype(np.float16))
        acc["n"].append(n)
        acc["y"].append(np.clip(s1 - tw, 0, 600).astype(np.float32))
        acc["stage"].append(np.array([stages[min(int((t - WIN / 2) // EPOCH), len(stages) - 1)] for t in tw], np.int8))
        acc["meta"].append((rid, subj, kind, lat, int(dup)))


# ---------------------------------------------------------------- datasets
def boas(tmp, limit):
    keys = s3_list(S3_OPENNEURO, "ds005555/")
    pid = {}
    with open(fetch(f"{S3_OPENNEURO}/ds005555/participants.tsv", tmp / "p.tsv")) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            pid[r["participant_id"]] = int(r["pid"])
    subs = sorted({k.split("/")[1] for k in keys if k.split("/")[1].startswith("sub-")}, key=lambda s: int(s[4:]))
    for sub in subs[:limit]:
        yield sub, (lambda sub=sub: _boas_one(tmp, sub, pid))


def _boas_one(tmp, sub, pid):
    base = f"{S3_OPENNEURO}/ds005555/{sub}/eeg/{sub}_task-Sleep_acq-"
    ev = fetch(base + "psg_events.tsv", tmp / "ev.tsv")
    with open(ev) as f:
        lab = [int(r["stage_hum"]) for r in csv.DictReader(f, delimiter="\t")]
    stages = [{0: W, 1: N1, 2: N2}.get(s, OTHER) for s in lab]
    raw = mne.io.read_raw_edf(fetch(base + "headband_eeg.edf", tmp / "hb.edf"), preload=True)
    x = raw.get_data(picks=["HB_1", "HB_2"]) * 1e6
    x = prep(x, int(raw.info["sfreq"]))
    tp, af = -(x[0] + x[1]) / 2, (x[0] - x[1]) / 2
    return np.stack([tp, af, -af, tp]), stages, 0.0, 1_000_000 + pid[sub], True


def hmc(tmp, limit):
    keys = s3_list(S3_PHYSIONET, "hmc-sleep-staging/1.1/recordings/")
    recs = sorted(k.split("/")[-1][:-4] for k in keys if re.search(r"SN\d+\.edf$", k))
    for sn in recs[:limit]:
        yield sn, (lambda sn=sn: _hmc_one(tmp, sn))


def _hmc_one(tmp, sn):
    base = f"{S3_PHYSIONET}/hmc-sleep-staging/1.1/recordings/{sn}"
    try:
        txt = fetch(base + "_sleepscoring.txt", tmp / "s.txt")
    except urllib.error.HTTPError:
        return None
    stages, t0 = {}, None
    with open(txt) as f:
        for row in list(csv.reader(f))[1:]:
            row = [c.strip() for c in row]
            on, ann = float(row[2]), row[4]
            if ann == "Lights off" and t0 is None:
                t0 = on
            elif ann.startswith("Sleep stage"):
                stages[int(round(on / EPOCH))] = {"W": W, "N1": N1, "N2": N2}.get(ann.split()[-1], OTHER)
    if not stages:
        return None
    st = [stages.get(i, OTHER) for i in range(max(stages) + 1)]
    raw = mne.io.read_raw_edf(fetch(base + ".edf", tmp / "h.edf"), preload=True)
    ch = {c: raw.get_data(picks=[c])[0] * 1e6 for c in ("EEG F4-M1", "EOG E1-M2", "EOG E2-M2")}
    x = prep(np.stack([ch["EEG F4-M1"], ch["EOG E1-M2"], ch["EOG E2-M2"]]), int(raw.info["sfreq"]))
    af = (x[1] - x[2]) / 2
    # scoring epochs run from the EDF start; lights-off, when given, starts the night
    return np.stack([-x[0], af, -af, -x[2]]), st, (t0 or 0.0), 2_000_000 + int(sn[2:]), False


def sedf(tmp, limit):
    import pandas as pd
    keys = s3_list(S3_PHYSIONET, "sleep-edfx/1.0.0/sleep-cassette/")
    psg = sorted(k for k in keys if k.endswith("-PSG.edf"))
    hyp = {k.split("/")[-1][:6]: k for k in keys if k.endswith("-Hypnogram.edf")}
    sheet = pd.read_excel(fetch(f"{S3_PHYSIONET}/sleep-edfx/1.0.0/SC-subjects.xls", tmp / "sc.xls"))
    lights = {(int(r.subject), int(r.night)): r.LightsOff for r in sheet.itertuples()}
    for k in psg[:limit]:
        name = k.split("/")[-1]
        yield name[:6], (lambda k=k, name=name: _sedf_one(tmp, k, name, hyp, lights))


def _sedf_one(tmp, k, name, hyp, lights):
    subj, night = int(name[3:5]), int(name[5])
    if name[:6] not in hyp or (subj, night) not in lights:
        return None
    raw = mne.io.read_raw_edf(fetch(f"{S3_PHYSIONET}/{k}", tmp / "p.edf"), preload=True)
    ann = mne.read_annotations(fetch(f"{S3_PHYSIONET}/{hyp[name[:6]]}", tmp / "h.edf"))
    dur = raw.n_times / raw.info["sfreq"]
    st = [OTHER] * int(dur // EPOCH)
    for on, d, desc in zip(ann.onset, ann.duration, ann.description):
        code = {"W": W, "1": N1, "2": N2}.get(desc.split()[-1], OTHER)
        for i in range(int(on // EPOCH), min(int((on + d) // EPOCH), len(st))):
            st[i] = code
    start = raw.info["meas_date"]
    lo = lights[subj, night]
    lo_dt = dt.datetime.combine(start.date(), lo, tzinfo=start.tzinfo)
    if lo_dt < start - dt.timedelta(hours=6):
        lo_dt += dt.timedelta(days=1)
    t0 = (lo_dt - start).total_seconds()
    if not 0 <= t0 < dur:
        return None
    x = raw.get_data(picks=["EEG Fpz-Cz", "EOG horizontal"]) * 1e6
    x = prep(x, int(raw.info["sfreq"]))
    af = x[1] / 2
    return np.stack([-x[0], af, -af, -x[0]]), st, t0, 3_000_000 + subj, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["boas", "hmc", "sedf"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    acc = {"sig": [], "n": [], "y": [], "stage": [], "meta": []}
    parts = args.out / f"{args.dataset}_parts"
    parts.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f"ext_{args.dataset}_"))
    try:
        gen = {"boas": boas, "hmc": hmc, "sedf": sedf}[args.dataset](tmp, args.limit)
        for i, (rid, load_rec) in enumerate(gen):
            part = parts / f"{rid}.npz"
            if not part.exists():
                one = {k: [] for k in acc}
                rec = load_rec()
                if rec is not None:
                    sig, st, t0, subj, dup = rec
                    cut(sig, st, t0, subj, rid, dup, one)
                    print(f"{i:4d} {rid}: {len(st)} epochs, t0 {t0:.0f}s, episodes "
                          + ", ".join(f"{'N' if m[2] == 0 else 'R'}{m[3]:.0f}s" for m in one["meta"]), flush=True)
                np.savez(part, n=np.array(one["n"], np.int64),
                         sig=np.concatenate(one["sig"], 1) if one["sig"] else np.zeros((4, 0), np.float16),
                         y=np.concatenate(one["y"]) if one["y"] else np.zeros(0, np.float32),
                         stage=np.concatenate(one["stage"]) if one["stage"] else np.zeros(0, np.int8),
                         meta=np.array(one["meta"], dtype=object).reshape(-1, 5))
            z = np.load(part, allow_pickle=True)
            T = int(WIN * FS)
            o = 0
            for j, n in enumerate(z["n"]):
                acc["sig"].append(z["sig"][:, o:o + n * T]); o += n * T
                acc["n"].append(int(n))
                acc["meta"].append(tuple(z["meta"][j]))
            if len(z["n"]):
                acc["y"].append(z["y"]); acc["stage"].append(z["stage"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    n = np.array(acc["n"])
    T = int(WIN * FS)
    meta = np.array(acc["meta"], dtype=object)
    np.savez(args.out / f"{args.dataset}.npz", sig=np.concatenate(acc["sig"], 1),
             rec_off=np.r_[0, np.cumsum(n)[:-1]] * T, rec_n=n,
             rec_subject=meta[:, 1].astype(np.int64), rec_kind=meta[:, 2].astype(np.int8),
             rec_lat=meta[:, 3].astype(np.float32), rec_dup=meta[:, 4].astype(bool),
             y=np.concatenate(acc["y"]), stage=np.concatenate(acc["stage"]))
    with open(args.out / f"{args.dataset}_episodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rec_id", "subject", "kind", "latency_s", "tp10_dup", "n_win"])
        for m, k in zip(acc["meta"], n):
            w.writerow([*m, k])
    kinds = meta[:, 2].astype(int)
    print(f"{args.dataset}: {len(n)} episodes ({(kinds == 0).sum()} night, {(kinds == 1).sum()} re-onset), "
          f"{n.sum()} windows, {len(set(meta[:, 1]))} subjects")


if __name__ == "__main__":
    main()
