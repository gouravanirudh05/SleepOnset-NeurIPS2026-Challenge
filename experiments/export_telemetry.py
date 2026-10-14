"""Export Sleep-EDF *telemetry* (ST) pre-N2 windows as extra training data.

Sleep-EDF Expanded has two parts: the sleep-cassette (SC) study the track
uses (78 subjects, split 46/16/16), and a sleep-telemetry (ST) study of 22
other subjects (44 nights, temazepam/placebo), recorded with the same
Fpz-Cz / Pz-Oz derivations at 100 Hz. ST subjects never appear in the
warm-up test split, so they are clean extra training subjects.

``Kemp2000Telemetry`` subclasses neuralfetch's SC study, so the windows go
through the unchanged neuralbench ``eeg/sleep_onset`` pipeline (filtering,
resampling, scaler, ``AddSleepOnsetTargets``) exactly as the competition
data does. All three neuralbench splits are concatenated: every ST window
is training data. Each subject had one placebo and one temazepam night
(``ST-subjects.xls``); ``--nights`` picks which to export, since
benzodiazepines change the sleep EEG spectrum.

    aws s3 sync --no-sign-request s3://physionet-open/sleep-edfx/1.0.0/sleep-telemetry/ \
        <data>/Kemp2000Telemetry/physionet-sleep-data/
    python experiments/export_telemetry.py --data <data> --out <arrays>/st.npz
"""

import argparse
import sys
import typing as tp
from pathlib import Path

import mne
import numpy as np
import torch
from neuralfetch.studies.kemp2000analysis import Kemp2000Analysis
from neuralset.events import study

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_utils.nb_task import load_task  # noqa: E402


class Kemp2000Telemetry(Kemp2000Analysis):
    """Sleep-EDF telemetry nights (ST7SSN*), same layout as the SC study."""

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    url: tp.ClassVar[str] = "https://physionet.org/files/sleep-edfx/1.0.0/sleep-telemetry/"
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=44, num_subjects=22, num_events_in_query=1,
        event_types_in_query={"Eeg", "SleepStage"},
        data_shape=(2, 3000000), frequency=100.0,
        query='subject == "Kemp2000Telemetry/01" and session == 1',
    )
    # subject -> night number (ST-subjects.xls); the other night is temazepam.
    PLACEBO: tp.ClassVar[dict[int, int]] = {
        1: 1, 2: 2, 4: 1, 5: 2, 6: 1, 7: 1, 8: 2, 9: 2, 10: 1, 11: 2, 12: 1,
        13: 2, 14: 1, 15: 1, 16: 2, 17: 1, 18: 2, 19: 2, 20: 1, 21: 2, 22: 1, 24: 1}
    NIGHTS: tp.ClassVar[str] = "all"

    def _download(self, overwrite: bool = False) -> None:
        raise RuntimeError(f"download the ST files with `aws s3 sync` ({self.url})")

    def iter_timelines(self):
        folder = self.path / "physionet-sleep-data"
        for subject in range(1, 25):
            for session in (1, 2):
                placebo = self.PLACEBO.get(subject) == session
                if self.NIGHTS != "all" and placebo != (self.NIGHTS == "placebo"):
                    continue
                eeg = list(folder.glob(f"ST7{subject:02}{session}*-PSG.edf"))
                hyp = list(folder.glob(f"ST7{subject:02}{session}*-Hypnogram.edf"))
                if len(eeg) == 1 and len(hyp) == 1:
                    yield dict(subject=f"{subject:02}", session=session,
                               suffix=eeg[0].stem[6:8], hypno_suffix=hyp[0].stem[6:8])

    def _get_filenames(self, timeline):
        base = self.path / "physionet-sleep-data" / f"ST7{timeline['subject']}{timeline['session']}"
        return (Path(f"{base}{timeline['suffix']}-PSG.edf"),
                Path(f"{base}{timeline['hypno_suffix']}-Hypnogram.edf"))

    def _load_raw(self, timeline):
        # ST names its marker channel "Marker" (SC: "Event marker").
        raw = mne.io.read_raw(self._get_filenames(timeline)[0])
        raw = raw.drop_channels([c for c in raw.ch_names if "arker" in c])
        mapping, types = {}, {}
        for name in raw.ch_names:
            ch_type, ch_name = name.split(" ", 1)
            mapping[name] = ch_name
            types[ch_name] = ch_type.lower()
        raw = raw.rename_channels(mapping).set_channel_types(types)
        return raw.set_montage(mne.channels.make_standard_montage("standard_1020"),
                               on_missing="ignore")


class Kemp2000TelemetryPlacebo(Kemp2000Telemetry):
    NIGHTS: tp.ClassVar[str] = "placebo"
    _info: tp.ClassVar[study.StudyInfo] = Kemp2000Telemetry._info.model_copy(
        update={"num_timelines": 22})


class Kemp2000TelemetryTemazepam(Kemp2000Telemetry):
    NIGHTS: tp.ClassVar[str] = "temazepam"
    _info: tp.ClassVar[study.StudyInfo] = Kemp2000Telemetry._info.model_copy(
        update={"num_timelines": 22})


STUDY = {"all": "Kemp2000Telemetry", "placebo": "Kemp2000TelemetryPlacebo",
         "temazepam": "Kemp2000TelemetryTemazepam"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True,
                    help="folder holding Kemp2000Telemetry/physionet-sleep-data")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--nights", choices=list(STUDY), default="all")
    args = ap.parse_args()
    # Every variant reads the same files from Kemp2000Telemetry/.
    link = args.data / STUDY[args.nights]
    if not link.exists():
        link.symlink_to(args.data / "Kemp2000Telemetry", target_is_directory=True)
    loaders, meta = load_task("eeg", "sleep_onset", data_dir=args.data, seed=42,
                              batch_size=256,
                              overrides={"study.source.name": STUDY[args.nights]})
    X, y, subj = [], [], []
    for split in ("train", "val", "test"):
        dl = torch.utils.data.DataLoader(loaders[split].dataset, batch_size=256,
                                         shuffle=False, collate_fn=lambda b: b)
        for batch in dl:
            for xi, yi, info in batch:
                X.append(xi.numpy())
                y.append(float(yi))
                subj.append(1000 + info["subject_id"])
    X = np.stack(X).astype(np.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, X=X, y=np.array(y, np.float32), subject=np.array(subj))
    print("ST", args.nights, X.shape, f"subjects={len(set(subj))}", meta["ch_names"], meta["sfreq"])


if __name__ == "__main__":
    main()
