"""Reader for the TUH EEG Seizure Corpus (TUSZ v2): recordings in the benchmark's form.

A recording becomes the 18 TARGET_CHANNELS bipolar signals at 256 Hz in microvolts, in the
CHB-MIT channel order, exactly as src/siena.py: read_bipolar does for Siena, so that models
trained on CHB-MIT can be applied without changes.

  channels    TUSZ is referential. Labels look like 'EEG FP1-REF' or 'EEG FP1-LE' and use the
              older 10-20 names (T3, T4, T5, T6). Each bipolar channel is the difference of two
              electrodes of one recording, so the common reference cancels. Channels are found
              by label, never by position: their order differs between files.
  missing     a recording without all 19 electrodes is reported and not used; nothing is
              filled with zeros
  sampling    at least 250 Hz and different between files; resampled to 256 Hz on the
              continuous recording (scipy.signal.resample_poly) before any windowing
  seizures    from the .csv_bi file next to each EDF: rows of channel TERM labelled 'seiz',
              start and stop in seconds from the start of the recording

Expected layout: <root>/edf/<split>/<subject>/<session>/<montage>/<name>.edf and .csv_bi.
Written before access to the corpus, from its public documentation, and tested on synthetic
files and on a relabelled Siena recording (--self-test). Run the inventory first when the
data arrive: it reads headers and annotations only and lists everything unexpected.

Usage:  python -m src.tusz --self-test
        python -m src.tusz --split eval                 # inventory of data/tusz
Output: results_v2/revision/tusz/inventory_<split>.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

from .chbmit import FS_CHB, EdfHeader, Seizure, read_edf_header
from .config import DATA_ROOT, RESULTS_ROOT
from .siena import ELECTRODES, bipolar_pairs, physical_dimensions

TUSZ_ROOT = DATA_ROOT / "tusz"
OUT = RESULTS_ROOT / "revision" / "tusz"
SPLITS = ("train", "dev", "eval")
MIN_FS = 250.0
MICROVOLT = {"uv", "µv", "μv"}
LABEL = re.compile(r"^(?:EEG\s+)?([A-Z0-9]+)-(REF|LE|AR)$")


def electrode(label: str) -> tuple[str, str] | None:
    """'EEG FP1-REF' -> ('FP1', 'REF'); None for anything that is not a referential EEG
    channel ('EKG1-REF' gives ('EKG1', 'REF') and matches no electrode)."""
    m = LABEL.match(label.strip().upper())
    return (m.group(1), m.group(2)) if m else None


def electrode_index(labels: list[str]) -> tuple[dict[str, int], list[str]]:
    """Position of each needed electrode, and the problems found (empty if usable)."""
    parsed = [electrode(l) for l in labels]
    idx, problems, refs = {}, [], set()
    for e in ELECTRODES:
        hits = [i for i, p in enumerate(parsed) if p and p[0] == e]
        if len(hits) != 1:
            problems.append(f"{e} found {len(hits)} times")
        else:
            idx[e] = hits[0]
            refs.add(parsed[hits[0]][1])
    if len(refs) > 1:                       # the difference would not cancel the reference
        problems.append(f"mixed references {sorted(refs)}")
    return idx, problems


def check(path: Path, h: EdfHeader | None = None) -> tuple[dict[str, int], float, list[str]]:
    """Electrode positions, their sampling rate, and why the recording cannot be used."""
    h = h or read_edf_header(path)
    idx, problems = electrode_index(h.labels)
    rates = {h.fs[i] for i in idx.values()}
    fs = rates.pop() if len(rates) == 1 else float("nan")
    if np.isnan(fs):
        problems.append("electrodes have different sampling rates")
    elif fs < MIN_FS:
        problems.append(f"sampling rate {fs:g} Hz")
    dims = physical_dimensions(path)
    bad = sorted({dims[i] for i in idx.values() if dims[i].lower() not in MICROVOLT})
    if bad:
        problems.append(f"units {bad}")
    if h.n_records <= 0 or h.record_duration <= 0:
        problems.append("length not given in the header")
    return idx, fs, problems


def read_bipolar(path: Path, signal_fn=None) -> np.ndarray:
    """The recording as (18, samples) at 256 Hz in microvolts; raises if it is not usable.
    signal_fn(x, fs, key) is applied to the continuous signal, as for the other datasets."""
    h = read_edf_header(path)
    idx, fs, problems = check(path, h)
    if problems:
        raise ValueError(f"{path.name}: {'; '.join(problems)}")
    # Signals may have different rates, so a record is addressed by sample offsets.
    offsets = np.concatenate([[0], np.cumsum(h.samples_per_record)])
    raw = np.memmap(path, dtype="<i2", mode="r", offset=h.header_bytes)
    if len(raw) < h.n_records * offsets[-1]:
        raise ValueError(f"{path.name}: file shorter than its header says")
    raw = raw[:h.n_records * offsets[-1]].reshape(h.n_records, offsets[-1])
    sig = {}
    for e, i in idx.items():
        d = raw[:, offsets[i]:offsets[i + 1]].reshape(-1).astype(np.float32)
        gain = (h.phys_max[i] - h.phys_min[i]) / ((h.dig_max[i] - h.dig_min[i]) or 1.0)
        sig[e] = ((d - h.dig_min[i]) * gain + h.phys_min[i]).astype(np.float32)
    x = np.stack([sig[a] - sig[b] for a, b in bipolar_pairs()])
    r = Fraction(FS_CHB / fs).limit_denominator(1000)
    if abs(float(r) * fs - FS_CHB) > 1e-6:
        raise ValueError(f"{path.name}: {fs} Hz cannot be converted exactly to {FS_CHB:g} Hz")
    if r != 1:
        x = resample_poly(x, r.numerator, r.denominator, axis=-1).astype(np.float32)
    return signal_fn(x, FS_CHB, path.name) if signal_fn is not None else x


def read_seizures(edf: Path) -> list[Seizure]:
    """Seizures of a recording from its .csv_bi file; a missing file raises, because it
    must not be mistaken for a recording without seizures."""
    lines = [l for l in edf.with_suffix(".csv_bi").read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]
    out = []
    for row in csv.DictReader(lines):
        if row["channel"] != "TERM" or row["label"] not in ("seiz", "bckg"):
            raise ValueError(f"{edf.name}: unexpected annotation {row}")
        if row["label"] == "seiz":
            a, b = float(row["start_time"]), float(row["stop_time"])
            if not 0 <= a < b:
                raise ValueError(f"{edf.name}: seizure from {a} to {b} s")
            out.append(Seizure(edf.name, a, b))
    return sorted(out, key=lambda z: z.start_s)


def recordings(split: str, root: Path = TUSZ_ROOT) -> list[tuple[str, Path]]:
    """(subject, EDF path) of a split. The subject is the folder below the split."""
    base = root / "edf" / split
    return [(p.relative_to(base).parts[0], p) for p in sorted(base.rglob("*.edf"))]


def inventory(split: str, root: Path = TUSZ_ROOT) -> pd.DataFrame:
    """One row per recording: usable or why not, sampling rate, length, seizures."""
    rows = []
    for sub, p in recordings(split, root):
        row = {"subject": sub, "recording": p.stem, "montage": p.parent.name}
        try:
            h = read_edf_header(p)
            _, fs, problems = check(p, h)
            zs = read_seizures(p)
            row |= {"fs": fs, "duration_s": h.duration, "n_seizures": len(zs),
                    "seizure_s": sum(z.duration for z in zs)}
            # One second of tolerance: the last record of an EDF may be incomplete
            if zs and zs[-1].end_s > h.duration + 1:
                problems.append("a seizure ends after the recording")
        except (ValueError, OSError, KeyError) as e:
            problems = [f"{type(e).__name__}: {e}"]
        rows.append(row | {"usable": not problems, "problems": "; ".join(problems)})
    return pd.DataFrame(rows)


# --- Self-test ------------------------------------------------------------------------------

def write_edf(path: Path, labels, signals, rates, record_s: int = 1, units: str = "uV") -> None:
    """A minimal EDF with one sampling rate per signal, for the tests."""
    n_rec = len(signals[0]) // int(rates[0] * record_s)
    ns, lim = len(labels), 3276.7

    def f(values, width):
        return "".join(str(v)[:width].ljust(width) for v in values)
    head = (f(["0"], 8) + f(["X X X X"], 80) + f(["Startdate X X X X"], 80) + "01.01.0100.00.00"
            + f([256 * (ns + 1)], 8) + f([""], 44) + f([n_rec], 8) + f([record_s], 8)
            + f([ns], 4) + f(labels, 16) + f([""] * ns, 80) + f([units] * ns, 8)
            + f([-lim] * ns, 8) + f([lim] * ns, 8) + f([-32767] * ns, 8) + f([32767] * ns, 8)
            + f([""] * ns, 80) + f([int(r * record_s) for r in rates], 8) + f([""] * ns, 32))
    dig = [np.clip(np.round(np.asarray(s) * 10), -32767, 32767).astype("<i2")
           .reshape(n_rec, -1) for s in signals]
    path.write_bytes(head.encode("ascii") + np.concatenate(dig, axis=1).tobytes())


def self_test() -> None:
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "edf" / "eval" / "aaaaaaaa" / "s001_2010" / "01_tcp_ar"
        d.mkdir(parents=True)
        # Every electrode carries its own frequency, plus one large common reference signal
        for fs in (250, 256, 400, 500, 512, 1000):
            t = np.arange(20 * fs) / fs
            f0 = {e: 2.0 + k for k, e in enumerate(ELECTRODES)}
            ref = 300 * np.sin(2 * np.pi * 0.7 * t)
            names = list(rng.permutation(ELECTRODES))
            sig = [50 * np.sin(2 * np.pi * f0[e] * t) + ref for e in names]
            p = d / f"synthetic_{fs}.edf"
            # Extra channels before, between and after, one of them at another rate
            write_edf(p, ["EEG EKG1-REF", *[f"EEG {e}-REF" for e in names[:7]], "PHOTIC PH",
                          *[f"EEG {e}-REF" for e in names[7:]], "EEG A1-REF"],
                      [ref, *sig[:7], np.zeros(20 * 100), *sig[7:], ref],
                      [fs] * 8 + [100] + [fs] * 13)
            p.with_suffix(".csv_bi").write_text(
                "# version = csv_v1.0.0\n# duration = 20.0000 secs\n#\n"
                "channel,start_time,stop_time,label,confidence\n"
                "TERM,0.0000,4.5000,bckg,1.0000\nTERM,4.5000,12.2500,seiz,1.0000\n"
                "TERM,12.2500,20.0000,bckg,1.0000\n", encoding="utf-8")
            x, s = read_bipolar(p), np.arange(20 * 256) / 256
            want = np.stack([50 * (np.sin(2 * np.pi * f0[a] * s) - np.sin(2 * np.pi * f0[b] * s))
                             for a, b in bipolar_pairs()])
            assert x.shape == want.shape, (fs, x.shape)
            err = np.abs(x - want)[:, 256:-256].max()       # resampling has edge effects
            assert err < 0.5, (fs, err)
            z = read_seizures(p)
            assert [(a.start_s, a.end_s) for a in z] == [(4.5, 12.25)]
            print(f"  {fs:4d} Hz: 18 channels in order, largest error {err:.3f} uV of 100")
        # Files that must be refused
        def refused(name, labels, units="uV", why=""):
            p = d / f"{name}.edf"
            write_edf(p, labels, [np.zeros(2500)] * len(labels), [250] * len(labels),
                      units=units)
            p.with_suffix(".csv_bi").write_text(
                "channel,start_time,stop_time,label,confidence\nTERM,0,10,bckg,1\n")
            try:
                read_bipolar(p)
            except ValueError as e:
                assert why in str(e), e
                print(f"  refused: {e}")
            else:
                raise AssertionError(f"{name} was accepted")
        full = [f"EEG {e}-LE" for e in ELECTRODES]
        refused("no_cz", [l for l in full if "CZ" not in l], why="CZ found 0 times")
        refused("twice", [*full, "EEG O1-LE"], why="O1 found 2 times")
        refused("mixed", ["EEG C3-REF" if l == "EEG C3-LE" else l for l in full],
                why="mixed references")
        refused("millivolt", full, units="mV", why="units")
        (d / "no_labels.edf").write_bytes((d / "synthetic_250.edf").read_bytes())
        inv = inventory("eval", Path(tmp))
        assert len(inv) == 11 and inv.usable.sum() == 6, inv
        assert "FileNotFoundError" in inv.set_index("recording").problems["no_labels"]
        assert set(inv.subject) == {"aaaaaaaa"}

        # A real recording: Siena relabelled in TUSZ's style must give Siena's own result
        from . import siena
        real = sorted(siena.SIENA_ROOT.glob("PN*/*.edf"), key=lambda q: q.stat().st_size)
        if not real:
            print("  no Siena recording here: real-data comparison skipped")
        else:
            src, h = real[0], read_edf_header(real[0])
            b = bytearray(src.read_bytes())
            for e, i in siena.electrode_index(h.labels).items():
                b[256 + 16 * i:256 + 16 * (i + 1)] = f"EEG {e}-REF".ljust(16).encode()
            p = d / "siena_relabelled.edf"
            p.write_bytes(b)
            assert np.array_equal(read_bipolar(p), siena.read_bipolar(src))
            print(f"  {src.name} relabelled: identical to src/siena.py")
    print("self-test passed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=SPLITS, default="eval")
    ap.add_argument("--root", type=Path, default=TUSZ_ROOT)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    inv = inventory(args.split, args.root)
    if inv.empty:
        raise SystemExit(f"no EDF files under {args.root / 'edf' / args.split}")
    OUT.mkdir(parents=True, exist_ok=True)
    inv.to_csv(OUT / f"inventory_{args.split}.csv", index=False)
    ok = inv[inv.usable]
    with_z = ok.groupby("subject").n_seizures.sum()
    print(f"{args.split}: {len(inv)} recordings, {inv.subject.nunique()} subjects; usable "
          f"{len(ok)} recordings, {ok.subject.nunique()} subjects ({int((with_z > 0).sum())} "
          f"with a seizure), {ok.duration_s.sum() / 3600:.1f} h, {int(ok.n_seizures.sum())} "
          f"seizures")
    print("\nsampling rates:", ok.fs.value_counts().to_dict())
    print("montages:", ok.montage.value_counts().to_dict())
    if len(ok) < len(inv):
        print("\nnot usable:\n" + inv[~inv.usable].problems.value_counts().to_string())


if __name__ == "__main__":
    main()
