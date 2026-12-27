"""CHB-MIT models on the TUH EEG Seizure Corpus, without any training on TUSZ.

The models are those of the CHB-MIT -> Siena experiment (src/cross_dataset.py), trained once
per pipeline and seed set on CHB-MIT, and the two classical baselines fitted on the same
CHB-MIT training persons. They are applied to every complete 10 s window of every usable
recording of one TUSZ split (default: the official eval split), with the preprocessing,
labels and event scoring of the benchmark. Nothing is tuned on TUSZ: the threshold is 0.5
and the score fusion weight is the one chosen on the CHB-MIT validation persons.

Reported:
  windows   macro F1, AUPRC, AUROC, sensitivity and specificity at the prevalence of the
            recordings, pooled over all windows and as the mean over subjects. A subject
            enters the mean only with both ictal and non-ictal windows; the number is given.
  events    seizure sensitivity and false alarms per hour (SzCORE, src/events.py). TUSZ
            recordings are short and selected, so the false alarm rate does not represent
            continuous monitoring.

The probability of every window is stored, so other thresholds or metrics need no new pass.
An interrupted run continues where it stopped, and refuses to if the settings changed.
Recordings that cannot be used (src/tusz.py: inventory) are listed in the output.

Needs the trained models (results_v2/cross/<run>/models, lab PC) and the CHB-MIT corpus.
P6 is not offered: its artefact removal was set up on the CHB-MIT and Siena recordings.

Usage:  python -m src.tusz_eval --pipeline P1 --device cuda --jobs 4
        python -m src.tusz_eval --pipeline P1 --limit 5      # short check
Output: results_v2/revision/tusz/<split>_<pipeline>/ (probs/<recording>.npz, windows.csv,
        subjects.csv, events.csv, recordings.csv, summary.csv, meta.json)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

from . import baselines, tusz
from .chbmit import FS_CHB, read_edf_header
from .chbmit_prep import prepare
from .chbmit_run import inner_split
from .config import RESULTS_ROOT, runtime_env
from .datasets import corpus_builder
from .events import BASELINES, THRESHOLD, WIN_S, load_models, masks_1hz, predict, score_events
from .preprocess import PIPELINES, Pipeline, artifact_mask

MAINS_TUSZ = 60.0                          # recorded in Philadelphia
CROSS = RESULTS_ROOT / "cross"


def pipeline_for_tusz(name: str) -> Pipeline:
    p = PIPELINES[name]
    return replace(p, notch_hz=MAINS_TUSZ) if p.notch_hz == "mains" else p


def window_labels(t0: np.ndarray, seizures) -> np.ndarray:
    """1 where a window overlaps a seizure at all, as in chbmit.py: plan_windows."""
    y = np.zeros(len(t0), np.int64)
    for z in seizures:
        y |= (t0 < z.end_s) & (t0 + WIN_S > z.start_s)
    return y


def windows_of(path: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    """All complete 10 s windows after the signal steps. Runs in a worker process."""
    p = pipeline_for_tusz(name)
    x = tusz.read_bipolar(path, p.apply_signal if p.has_signal_steps else None)
    n = int(WIN_S * FS_CHB)
    starts = np.arange(0, x.shape[1] - n + 1, n)
    return np.stack([x[:, s:s + n] for s in starts]).astype(np.float32), starts / FS_CHB


def fit_baselines(name: str) -> dict:
    """logvar and shallow on all CHB-MIT training persons, as in src/cross_dataset.py."""
    p = PIPELINES[name].for_dataset("chbmit")
    build = corpus_builder("chbmit")
    d = build(verbose=False, signal_fn=p.apply_signal if p.has_signal_steps else None,
              signal_tag=p.signal_tag)
    fit = np.arange(len(d["y"]))
    if p.reject:
        tr, va = inner_split(d["group"], fit, d["y"])
        rej = artifact_mask(build(verbose=False)["X"])
        fit = np.concatenate([tr[~rej[tr]], va[~rej[va]]])
    else:
        fit = np.concatenate(inner_split(d["group"], fit, d["y"]))
    return {b: baselines.make_clf().fit(fn(d["X"])[fit], d["y"][fit])
            for b, fn in BASELINES.items()}


def probabilities(windows: np.ndarray, pipe: Pipeline, nets: dict, blend: dict, clfs: dict,
                  device: str) -> dict[str, np.ndarray]:
    """'<model>|<run>' -> ictal probability per window; the baselines have no run."""
    out = {f"{b}|": c.predict_proba(BASELINES[b](windows))[:, 1] for b, c in clfs.items()}
    if nets:
        x1, x2, _ = prepare(windows, norm=pipe.norm)
        x1, x2 = torch.from_numpy(x1), torch.from_numpy(x2)
        for run, models in nets.items():
            p = {m: predict(net, x1, x2, device) for m, net in models.items()}
            w = blend[run]
            p["score"] = w * p["raw1d"] + (1 - w) * p["spec2d"]
            out |= {f"{m}|{run}": v for m, v in p.items()}
    return {k: v.astype(np.float32) for k, v in out.items()}


def window_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    hyp = p > THRESHOLD
    return {"f1_macro": f1_score(y, hyp, average="macro", zero_division=0),
            "auprc": average_precision_score(y, p), "auc": roc_auc_score(y, p),
            "sensitivity": hyp[y == 1].mean(), "specificity": 1 - hyp[y == 0].mean()}


def evaluate(out: Path, recs: pd.DataFrame) -> pd.DataFrame:
    """All metrics from the stored probabilities."""
    data = []
    for r in recs.itertuples():
        with np.load(out / "probs" / f"{r.recording}.npz") as z:
            data.append((r, {k: z[k] for k in z.files}))
    keys = [k for k in data[0][1] if "|" in k]
    y = np.concatenate([d["y"] for _, d in data])
    sub = np.concatenate([np.repeat(r.subject, len(d["y"])) for r, d in data])
    both = [s for s in pd.unique(sub) if 0 < y[sub == s].mean() < 1]
    if not both:
        raise SystemExit("no subject with both ictal and non-ictal windows")
    win, per, ev = [], [], []
    for k in keys:
        m, run = k.split("|")
        p = np.concatenate([d[k] for _, d in data])
        win.append({"model": m, "run": run, "windows": len(y), "ictal": int(y.sum()),
                    **window_metrics(y, p)})
        per += [{"model": m, "run": run, "subject": s, "windows": int((sub == s).sum()),
                 "ictal": int(y[sub == s].sum()), **window_metrics(y[sub == s], p[sub == s])}
                for s in both]
        for r, d in data:
            zs = [tusz.Seizure(r.recording, a, b) for a, b in d["seizures"]]
            n_ref, tp, fp = score_events(*masks_1hz(r.duration_s, zs, d["t0"],
                                                    d[k] > THRESHOLD))
            ev.append({"model": m, "run": run, "subject": r.subject, "recording": r.recording,
                       "seizure_events": n_ref, "detected": tp, "false_alarms": fp,
                       "hours": r.duration_s / 3600})
    win, per, ev = pd.DataFrame(win), pd.DataFrame(per), pd.DataFrame(ev)
    win.to_csv(out / "windows.csv", index=False)
    per.to_csv(out / "subjects.csv", index=False)
    ev.to_csv(out / "events.csv", index=False)

    # Mean and SD over seed sets; the baselines have one fit
    e = ev.groupby(["model", "run"])[["seizure_events", "detected", "false_alarms",
                                      "hours"]].sum()
    t = pd.DataFrame({
        "f1_macro_subjects": per.groupby(["model", "run"]).f1_macro.mean(),
        "auprc_subjects": per.groupby(["model", "run"]).auprc.mean(),
        "f1_macro_pooled": win.set_index(["model", "run"]).f1_macro,
        "auprc_pooled": win.set_index(["model", "run"]).auprc,
        "event_sensitivity": e.detected / e.seizure_events,
        "fa_per_hour": e.false_alarms / e.hours})
    g = t.groupby("model")
    s = g.mean().join(g.std(ddof=1), rsuffix="_sd")
    s.insert(0, "seed_sets", g.size())
    s.insert(1, "subjects_in_mean", len(both))
    s.to_csv(out / "summary.csv")
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="P1", choices=["P0", "P1", "P2", "P3", "P4", "P5"])
    ap.add_argument("--split", default="eval", choices=tusz.SPLITS)
    ap.add_argument("--repeats", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--root", type=Path, default=tusz.TUSZ_ROOT)
    ap.add_argument("--out", type=Path, default=tusz.OUT)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--jobs", type=int, default=1, help="processes reading recordings")
    ap.add_argument("--limit", type=int, default=None, help="first recordings only")
    ap.add_argument("--baselines-only", action="store_true",
                    help="no deep models (to test without the trained models)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t_start = time.time()
    pipe = pipeline_for_tusz(args.pipeline)
    out = args.out / (f"{args.split}_{args.pipeline}"
                      + ("_baselines" if args.baselines_only else "")
                      + (f"_first{args.limit}" if args.limit else ""))

    nets, blend = {}, {}
    for r in [] if args.baselines_only else args.repeats:
        tag = f"chbmit_to_siena_{args.pipeline}" + (f"_r{r}" if r else "") + "_cuda"
        meta = json.loads((CROSS / tag / "meta.json").read_text(encoding="utf-8"))
        if meta["pipeline"]["name"] != args.pipeline or meta["args"]["repeat"] != r:
            raise SystemExit(f"{tag}: meta.json describes another run")
        nets[tag], blend[tag] = load_models(CROSS / tag / "models", None, args.device), \
            float(meta["score_blend_w"])

    # A stored probability is only reused if it was computed with the same settings
    settings = {"split": args.split, "pipeline": pipe.describe(), "runs": sorted(nets),
                "blend": blend, "window_s": WIN_S}
    (out / "probs").mkdir(parents=True, exist_ok=True)
    f = out / "settings.json"
    if f.exists() and json.loads(f.read_text(encoding="utf-8")) != json.loads(
            json.dumps(settings)):
        raise SystemExit(f"{out} was made with other settings; move it away first")
    f.write_text(json.dumps(settings, indent=2), encoding="utf-8")

    inv = tusz.inventory(args.split, args.root)
    if inv.empty:
        raise SystemExit(f"no EDF files under {args.root / 'edf' / args.split}")
    if inv.recording.duplicated().any():
        raise SystemExit("recording names are not unique")
    short = inv.usable & (inv.duration_s < WIN_S)
    inv.loc[short, ["usable", "problems"]] = [False, "shorter than one window"]
    inv.to_csv(out / "recordings.csv", index=False)
    paths = {p.stem: p for _, p in tusz.recordings(args.split, args.root)}
    recs = inv[inv.usable].head(args.limit) if args.limit else inv[inv.usable]
    todo = [r for r in recs.recording if not (out / "probs" / f"{r}.npz").exists()]
    print(f"TUSZ {args.split}, {args.pipeline}: {len(recs)} usable of {len(inv)} recordings, "
          f"{recs.subject.nunique()} subjects, {len(todo)} to compute", flush=True)

    clfs = fit_baselines(args.pipeline) if todo else {}
    with ProcessPoolExecutor(max(args.jobs, 1)) as pool:
        queue, pending = list(todo), []
        for done in range(1, len(todo) + 1):
            while queue and len(pending) < 2 * args.jobs:     # few recordings in memory
                name = queue.pop(0)
                pending.append((name, pool.submit(windows_of, paths[name], args.pipeline)))
            name, fut = pending.pop(0)
            x, t0 = fut.result()
            zs = tusz.read_seizures(paths[name])
            tmp = out / "probs" / f"{name}.tmp.npz"           # never a half-written result
            np.savez(tmp, t0=t0, y=window_labels(t0, zs),
                     seizures=np.array([(z.start_s, z.end_s) for z in zs]).reshape(-1, 2),
                     **probabilities(x, pipe, nets, blend, clfs, args.device))
            tmp.replace(out / "probs" / f"{name}.npz")
            if done % 25 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} ({time.time() - t_start:.0f} s)", flush=True)

    s = evaluate(out, recs)
    (out / "meta.json").write_text(json.dumps(settings | {
        "recordings": len(recs), "subjects": int(recs.subject.nunique()),
        "not_usable": int((~inv.usable).sum()), "hours": float(recs.duration_s.sum() / 3600),
        "threshold": THRESHOLD, "env": runtime_env() | {"device": args.device},
        "elapsed_s": round(time.time() - t_start, 1)}, indent=2), encoding="utf-8")
    print(s.round(3).to_string())
    print(f"\nsaved: {out} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
