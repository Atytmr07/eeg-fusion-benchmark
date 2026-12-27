"""Check src/tusz_eval.py with the trained models on Siena recordings relabelled as TUSZ.

The CHB-MIT -> Siena models were already applied to the complete Siena recordings
(src/events.py), and the event counts of every model and person are stored in
results_v2/cross/<run>/events/perperson.csv. This script copies the recordings of a few
Siena patients into TUSZ's folder layout with TUSZ's electrode names and annotation files,
runs tusz_eval on them and compares the counts. The signal is the same, so the counts should
be too. Rounding on another computer can move a window that lies at the threshold.

Usage:  python -m src.tusz_siena_check --pipeline P1 --device cuda --jobs 4
Output: data/tusz_siena_check/ (copies and results; not in git, can be deleted)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import siena, tusz_eval
from .chbmit import read_edf_header
from .config import DATA_ROOT
from .events import person_recordings

OUT = DATA_ROOT / "tusz_siena_check"
COUNTS = ["seizure_events", "detected", "false_alarms"]


def relabel(patients: list[str], root: Path) -> None:
    """Siena recordings as TUSZ files. Only the header labels change, not the signal."""
    for s in patients:
        for path, seizures, limit in person_recordings("siena", [s]):
            if limit is not None:
                raise SystemExit(f"{path.name}: only part of the recording is used")
            d = root / "edf" / "eval" / s / "s001" / "01_tcp_ar"
            d.mkdir(parents=True, exist_ok=True)
            b = bytearray(path.read_bytes())
            for e, i in siena.electrode_index(read_edf_header(path).labels).items():
                b[256 + 16 * i:272 + 16 * i] = f"EEG {e}-REF".ljust(16).encode("ascii")
            (d / path.name).write_bytes(b)
            (d / path.name).with_suffix(".csv_bi").write_text(
                "channel,start_time,stop_time,label,confidence\n" + "".join(
                    f"TERM,{z.start_s},{z.end_s},seiz,1.0\n" for z in seizures),
                encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="P1", choices=["P0", "P1", "P3", "P4", "P5"],
                    help="not P2: its notch is 50 Hz for Siena and 60 Hz for TUSZ")
    ap.add_argument("--patients", nargs="+", default=["PN00", "PN05", "PN11"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--baselines-only", action="store_true")
    args = ap.parse_args()

    root = OUT / "_".join(args.patients)
    relabel(args.patients, root)
    sys.argv = ["tusz_eval", "--pipeline", args.pipeline, "--root", str(root), "--out",
                str(root / "results"), "--device", args.device, "--jobs", str(args.jobs),
                "--threads", str(args.threads)] + ["--baselines-only"] * args.baselines_only
    tusz_eval.main()

    first = f"chbmit_to_siena_{args.pipeline}_cuda"
    name = f"eval_{args.pipeline}" + ("_baselines" if args.baselines_only else "")
    new = pd.read_csv(root / "results" / name / "events.csv")
    new["run"] = new["run"].fillna(first)              # the baselines have one fit
    new = new.groupby(["run", "model", "subject"])[COUNTS].sum()
    old = pd.concat([
        pd.read_csv(tusz_eval.CROSS / run / "events" / "perperson.csv").assign(run=run)
        for run in new.index.unique("run")]).rename(columns={"patient": "subject"})
    both = new.join(old.set_index(["run", "model", "subject"])[COUNTS], rsuffix="_stored")
    if both.isna().any(axis=None):
        raise SystemExit("no stored counts for:\n" + both[both.isna().any(axis=1)].to_string())
    differ = both[(both[COUNTS].to_numpy()
                   != both[[f"{c}_stored" for c in COUNTS]].to_numpy()).any(axis=1)]
    print(f"\n{len(both)} comparisons with src/events.py, {len(differ)} differ")
    if len(differ):
        print(differ.astype(int).to_string())


if __name__ == "__main__":
    main()
