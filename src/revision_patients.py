"""Subject characteristics for the revision: seizures and recording quality per person.

One row per held-out person (the LOSO unit: chb01 and chb21 are one person), to be related
to the person's macro F1 later. Two parts:

  seizures   from the annotations only: number, durations, rate per recorded hour, and for
             Siena the published age, sex, seizure type and localisation. CHB-MIT publishes
             no seizure types.
  quality    from the raw signal of EVERY recording (all EDF files are needed). The signal is
             the unfiltered 18-channel bipolar signal at 256 Hz, cut into 10 s windows.
             Windows closer than 5 min to a seizure are left out, so that the measures
             describe the recording and not the seizures:
               amplitude_uv   standard deviation, median over channels
               flat_share     share of windows with a flat channel or a constant segment (the
                              technical rejection rule of pipeline P4)
               high_amp_share share of windows with more than 500 uV on any channel
               line_db        power at the mains frequency (+-1 Hz; 60 Hz CHB-MIT, 50 Hz Siena)
                              over the neighbouring frequencies (2 to 5 Hz away), dB, median
                              over channels
               hf_share       share of the 1 to 64 Hz power above 30 Hz without the mains
                              band, median over channels: a proxy for muscle activity
               lf_ratio       power below 1 Hz over the 1 to 64 Hz power, median over
                              channels: a proxy for movement and electrode drift
             A person's value is the median over their windows (the mean for the shares).

The two datasets differ in equipment and filters, so the values should be compared within a
dataset only.

Usage:  python -m src.revision_patients --dataset siena --jobs 4
        python -m src.revision_patients --dataset chbmit --jobs 8
        python -m src.revision_patients --dataset chbmit --seizures-only   # no EDF needed
Output: results_v2/revision/patients/ (<dataset>_seizures.csv, <dataset>_persons.csv,
        <dataset>_quality_recordings.csv, <dataset>_quality_persons.csv)
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

from .chbmit import CHB_ROOT, FS_CHB, TARGET_CHANNELS, parse_summary, read_edf, read_edf_header
from .chbmit_corpus import CASES, subject_groups
from .config import RESULTS_ROOT
from .datasets import DATASETS
from .preprocess import artifact_mask
from .siena import SIENA_ROOT, SUBJECTS

OUT = RESULTS_ROOT / "revision" / "patients"
WIN_S = 10
MARGIN_S = 300.0
HIGH_UV = 500.0
MAINS = {"chbmit": 60.0, "siena": 50.0}
MEASURES = ("amplitude_uv", "flat_share", "high_amp_share", "line_db", "hf_share", "lf_ratio")
SHARES = ("flat_share", "high_amp_share")


def persons(dataset: str) -> dict[str, list[str]]:
    """Person (named as in the runs' events/perperson.csv) -> cases."""
    cases = np.array(CASES if dataset == "chbmit" else SUBJECTS)
    group = subject_groups(cases) if dataset == "chbmit" else cases
    out: dict[str, list[str]] = {}
    for g in dict.fromkeys(group):
        out[str(g)] = sorted(cases[group == g])
    return out


# --- Seizures ---------------------------------------------------------------------------------

def seizure_table(dataset: str) -> pd.DataFrame:
    """One row per annotated seizure used by the benchmark, from the corpus's own metadata
    when it is there, so that excluded recordings and Siena decisions are respected."""
    rows = []
    for person, cases in persons(dataset).items():
        for c in cases:
            if dataset == "siena":
                from .siena import excluded, parse_seizure_list
                for z in parse_seizure_list(c):
                    if not excluded(z):
                        rows.append({"person": person, "case": c, "recording": z.file,
                                     "duration_s": float((z.end - z.start) % 86400)})
            else:
                usable = usable_chb_files(c)
                for f, zs in parse_summary(CHB_ROOT / c / f"{c}-summary.txt").items():
                    rows += [{"person": person, "case": c, "recording": f,
                              "duration_s": z.duration} for z in zs if f in usable]
    return pd.DataFrame(rows)


def usable_chb_files(case: str) -> set[str]:
    """Recordings that have the 18 target channels, read from the summary file: it lists the
    montage before the recordings that use it, so no EDF is needed."""
    channels: set[str] = set()
    listing, usable = False, set()
    for line in (CHB_ROOT / case / f"{case}-summary.txt").read_text(
            encoding="utf-8", errors="replace").splitlines():
        if m := re.match(r"\s*Channel\s+\d+:\s*(\S+)", line):
            if not listing:
                channels = set()
            listing = True
            channels.add(m.group(1).upper())
            continue
        if line.strip():
            listing = False
        if m := re.match(r"\s*File Name:\s*(\S+)", line):
            # T8-P8 occurs twice in the montage and is numbered in the EDF header
            have = channels | {f"{ch}-0" for ch in channels} | {ch.removesuffix("-0")
                                                                for ch in channels}
            if {c.upper() for c in TARGET_CHANNELS} <= have:
                usable.add(m.group(1))
    return usable


def person_table(dataset: str, z: pd.DataFrame) -> pd.DataFrame:
    # Recorded hours: the event evaluation stored them for every held-out person.
    ev = pd.read_csv(RESULTS_ROOT / dataset / "loso_P0_cuda" / "events" / "perperson.csv")
    hours = ev.groupby("person").hours.first()
    n_ref = ev.groupby("person").seizure_events.first()
    rows = []
    for p, cases in persons(dataset).items():
        d = z[z.person == p].duration_s
        rows.append({"person": p, "cases": ",".join(cases), "hours": hours[p], "n_seizures": len(d),
                     "seizure_events_scored": int(n_ref[p]),
                     "seizure_total_s": d.sum(), "seizure_median_s": d.median(),
                     "seizure_min_s": d.min(), "seizure_max_s": d.max(),
                     "seizures_per_hour": len(d) / hours[p],
                     "ictal_share": d.sum() / (3600 * hours[p])})
    t = pd.DataFrame(rows)
    if dataset == "siena":
        info = pd.read_csv(SIENA_ROOT / "subject_info.csv", skipinitialspace=True)
        info.columns = info.columns.str.strip()
        t = t.merge(info[["patient_id", "age_years", "gender", "seizure", "localization",
                          "lateralization"]].rename(columns={
                              "patient_id": "person", "gender": "sex",
                              "seizure": "seizure_type"}), on="person", how="left",
                    validate="one_to_one")
    return t


# --- Recording quality --------------------------------------------------------------------------

def window_measures(x: np.ndarray, mains: float) -> dict[str, np.ndarray]:
    """x: (window, channel, time) in microvolts, unfiltered."""
    f, p = welch(x, fs=FS_CHB, nperseg=512, axis=-1)            # 0.5 Hz resolution
    off = np.abs(f - mains)
    line, near = off <= 1, (off >= 2) & (off <= 5)
    band = (f >= 1) & (f <= 64) & (off > 2)
    total = p[..., band].sum(-1) + 1e-12
    return {
        "amplitude_uv": np.median(x.std(-1), axis=1),
        "flat_share": artifact_mask(x, FS_CHB).astype(float),
        "high_amp_share": (np.abs(x - np.median(x, -1, keepdims=True)).max(-1)
                           > HIGH_UV).any(1).astype(float),
        "line_db": np.median(10 * np.log10((p[..., line].mean(-1) + 1e-12)
                                           / (p[..., near].mean(-1) + 1e-12)), axis=1),
        "hf_share": np.median(p[..., band & (f >= 30)].sum(-1) / total, axis=1),
        "lf_ratio": np.median(p[..., f < 1].sum(-1) / total, axis=1),
    }


def recording_quality(path: Path, seizures: list, limit: float | None, dataset: str) -> dict:
    """Window measures of one recording, seizures and their surroundings left out."""
    if dataset == "siena":
        from .siena import read_bipolar
        x = read_bipolar(path)
    else:
        x, _, fs = read_edf(path, list(TARGET_CHANNELS))
        if fs != FS_CHB:
            raise ValueError(f"{path.name}: {fs} Hz")
    n = int(WIN_S * FS_CHB)
    t0 = np.arange(0, x.shape[1] - n + 1, n)
    start = t0 / FS_CHB
    keep = np.ones(len(t0), bool) if limit is None else start + WIN_S <= limit
    for z in seizures:
        keep &= (start + WIN_S <= z.start_s - MARGIN_S) | (start >= z.end_s + MARGIN_S)
    t0 = t0[keep]
    parts = [window_measures(np.stack([x[:, s:s + n] for s in t0[i:i + 128]]), MAINS[dataset])
             for i in range(0, len(t0), 128)]
    m = {k: np.concatenate([q[k] for q in parts]) if parts else np.empty(0) for k in MEASURES}
    return {"recording": path.name, "hours": read_edf_header(path).duration / 3600,
            "windows": len(t0), "measures": m}


def aggregate(m: dict[str, np.ndarray]) -> dict:
    return {k: (float(np.mean(v)) if k in SHARES else float(np.median(v))) if len(v) else np.nan
            for k, v in m.items()}


def quality(dataset: str, jobs: int, only: list[str] | None
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    from .events import person_recordings
    todo = [(p, r) for p, cases in persons(dataset).items() if not only or p in only
            for r in person_recordings(dataset, cases)]
    print(f"{dataset}: {len(todo)} recordings, {jobs} jobs", flush=True)
    recs, pooled = [], {}
    t_start = time.time()
    with ProcessPoolExecutor(jobs) as pool:
        futures = [(p, pool.submit(recording_quality, *r, dataset)) for p, r in todo]
        for i, (p, fu) in enumerate(futures, 1):
            q = fu.result()
            recs.append({"person": p, "recording": q["recording"], "hours": q["hours"],
                         "windows": q["windows"], **aggregate(q["measures"])})
            pooled.setdefault(p, []).append(q["measures"])
            if i % 25 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)} ({time.time() - t_start:.0f} s)", flush=True)
    per = []
    for p, ms in pooled.items():
        m = {k: np.concatenate([q[k] for q in ms]) for k in MEASURES}
        per.append({"person": p, "recordings": len(ms), "windows": len(m["line_db"]),
                    **aggregate(m)})
    return pd.DataFrame(recs), pd.DataFrame(per)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--jobs", type=int, default=4,
                    help="recordings read at once; a long Siena recording needs a few GB")
    ap.add_argument("--seizures-only", action="store_true")
    ap.add_argument("--persons", nargs="*", default=None, help="a subset, to test the script")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    z = seizure_table(args.dataset)
    t = person_table(args.dataset, z)
    z.to_csv(args.out / f"{args.dataset}_seizures.csv", index=False)
    t.round(5).to_csv(args.out / f"{args.dataset}_persons.csv", index=False)
    print(t.round(3).to_string(index=False))
    print(f"{len(z)} seizures, {t.hours.sum():.1f} h")
    if args.seizures_only:
        return
    rec, per = quality(args.dataset, args.jobs, args.persons)
    rec.round(5).to_csv(args.out / f"{args.dataset}_quality_recordings.csv", index=False)
    per.round(5).to_csv(args.out / f"{args.dataset}_quality_persons.csv", index=False)
    print(per.round(3).to_string(index=False))
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
