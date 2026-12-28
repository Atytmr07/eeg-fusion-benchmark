"""The classical models of src/revision_baselines.py on complete recordings.

Nothing is tuned again: every fold uses the configuration selected on its validation persons
(results_v2/revision/baselines/<dataset>_<pipeline>/perfold.csv) and the same training
persons and seeds. The fitted models were not saved, so they are refitted, and their
predictions on the sampled test windows must match the stored ones. They are then applied to
every 10 s window of the held-out person's recordings.

The features of those windows come from src/window_probs.py (one npz per recording). Only the
fields y, t0, case, limit_s and shallow are read, so files without the deep models'
probabilities work too. The features of the sampled test windows are compared with those
computed from the corpus.

Settings, metrics and averaging are those of src/revision_full.py (sampled, adjusted, full).
Each classical model is compared with each fusion operator by the corrected paired t test,
Holm over the 25 comparisons of one setting and metric. This needs the operators' values
(results_v2/revision/full/<dataset>_<pipeline>/perperson.csv); without them the tests are
skipped and can be added later with --stats.

Usage:  python -m src.revision_baselines_full --dataset chbmit --pipeline P1 --jobs 4
        python -m src.revision_baselines_full --dataset chbmit --pipeline P1 --stats
        --features <folder>   npz files elsewhere than results_v2/revision/window_probs
        --partial             only the persons whose recordings are present (check, no tests)
Output: results_v2/revision/baselines_full/<dataset>_<pipeline>/ (perperson.csv, summary.csv,
        tests.csv, checks.json, probs/fold<k>.npz with the probability of every window)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .chbmit_baselines import shallow_features
from .chbmit_corpus import leave_one_subject_out
from .chbmit_run import inner_split
from .chbmit_stats import FUSION, ratios
from .config import RESULTS_ROOT, fold_seed, runtime_env
from .datasets import DATASETS, corpus_builder
from .events import WIN_S
from .preprocess import PIPELINES
from .revision_baselines import (ALL_SUBJECTS, MODELS, N_FEATURES, NEW, SEEDED, SEEDS, make,
                                 p_ictal)
from .revision_baselines import OUT as SAMPLED
from .revision_full import METRICS, SETTINGS, measure
from .revision_full import OUT as DEEP_FULL
from .stats import corrected_equivalence_bound, corrected_ttest, holm
from .window_probs import OUT as FEATURES

OUT = RESULTS_ROOT / "revision" / "baselines_full"
RECORDINGS = {"chbmit": 683, "siena": 41}
PRED_TOL = 1e-3          # refitted against stored probabilities
FEATURE_TOL = 1e-2       # log units, features of another computer against the corpus


def read_recording(path: Path) -> dict:
    """Windows of one recording. A recording scored only up to limit_s contributes the
    windows that end before it (src/revision_full.py)."""
    with np.load(path) as z:
        t0, limit = z["t0"].astype(float), float(z["limit_s"])
        keep = np.ones(len(t0), bool) if np.isnan(limit) else t0 + WIN_S <= limit + 1e-6
        X = z["shallow"][keep].astype(np.float64)
        if X.shape[1] != N_FEATURES or not np.isfinite(X).all():
            raise SystemExit(f"{path.name}: features {X.shape}, finite: {np.isfinite(X).all()}")
        return {"record": path.stem, "case": str(z["case"]), "y": z["y"][keep].astype(int),
                "t0": t0[keep], "X": X}


def prevalence_weights(y, case, y_full, case_full) -> np.ndarray:
    """Per case and class: windows in the complete recordings / sampled windows."""
    w = np.empty(len(y))
    for c in set(case):
        for k in (0, 1):
            m = (case == c) & (y == k)
            if m.any():
                w[m] = ((case_full == c) & (y_full == k)).sum() / m.sum()
    return w


def run_fold(fi: int, person: str, F, y, case, record, t0, tr_all, tr, te, files, cfgs,
             stored: Path, out: Path):
    recs = [read_recording(f) for f in files]
    yf, tf, Xf = (np.concatenate([r[k] for r in recs]) for k in ("y", "t0", "X"))
    rf = np.concatenate([np.full(len(r["y"]), r["record"]) for r in recs])
    cf = np.concatenate([np.full(len(r["y"]), r["case"]) for r in recs])

    # The sampled test windows inside the complete recordings: same label, same features.
    fdiff = 0.0
    for r in recs:
        i = te[record[te] == r["record"]]
        if not len(i):
            continue
        k = np.minimum(np.searchsorted(r["t0"], t0[i] - 1e-2), len(r["t0"]) - 1)
        if not (np.allclose(r["t0"][k], t0[i], atol=1e-2) and np.array_equal(r["y"][k], y[i])):
            raise SystemExit(f"{r['record']}: windows or labels differ from the corpus")
        fdiff = max(fdiff, float(np.abs(r["X"][k] - F[i]).max()))

    w = prevalence_weights(y[te], case[te], yf, cf)
    rows, probs, pdiff = [], {}, {}
    with np.load(stored / f"fold{fi}.npz") as z:
        if not (np.array_equal(z["idx_te"], te) and np.array_equal(z["y_te"], y[te])):
            raise SystemExit(f"fold {fi}: test windows differ from the stored run")
        old = {k: z[k] for k in z.files}
    for name in MODELS:
        fit_on = tr_all if name == "shallow" else tr
        for s in range(SEEDS if name in SEEDED else 1):
            key = f"{name}_s{s}" if name in SEEDED else name
            clf = make(name, cfgs[name], y[fit_on], fold_seed(20260727, s, fi, name))
            clf.fit(F[fit_on], y[fit_on])
            ps, pf = p_ictal(clf, F[te]), p_ictal(clf, Xf)
            pdiff[name] = max(pdiff.get(name, 0.0), float(np.abs(ps - old[key]).max()))
            probs[key] = pf.astype(np.float32)
            for setting, a in (("sampled", (y[te], ps)), ("adjusted", (y[te], ps, w)),
                               ("full", (yf, pf))):
                rows.append({"setting": setting, "model": name, "person": person, "fold": fi,
                             "seed": s, "n": len(a[0]), "n_ictal": int(a[0].sum()),
                             **measure(*a)})
    np.savez_compressed(out / "probs" / f"fold{fi}.npz", record=rf, t0=tf, y=yf, **probs)
    return fi, person, rows, fdiff, pdiff, len(files), len(yf), int(yf.sum())


def run(ds: str, pipeline: str, features: Path, jobs: int, partial: bool) -> Path:
    t_start = time.time()
    name = f"{ds}_{pipeline}"
    out = OUT / (name + ("_partial" if partial else ""))
    pipe = PIPELINES[pipeline].for_dataset(ds)
    d = corpus_builder(ds)(subjects=ALL_SUBJECTS[ds], verbose=False,
                           signal_fn=pipe.apply_signal if pipe.has_signal_steps else None,
                           signal_tag=pipe.signal_tag)
    y, group, case = d["y"], d["group"], d["subject"].astype(str)
    record = np.array([Path(str(r)).stem for r in d["record"]])
    t0 = d["t0"].astype(float)
    F = shallow_features(d["X"])

    files: dict[str, list[Path]] = {}
    for f in sorted(features.glob("*.npz")):
        with np.load(f) as z:
            files.setdefault(str(z["case"]), []).append(f)
    n = sum(map(len, files.values()))
    if n != RECORDINGS[ds] and not partial:
        raise SystemExit(f"{features}: {n} recordings, expected {RECORDINGS[ds]}")

    pf = pd.read_csv(SAMPLED / name / "perfold.csv")
    jobs_list = []
    for fi, (_, tr_all, te) in enumerate(leave_one_subject_out(group)):
        fs = [f for c in sorted(set(case[te])) for f in files.get(c, [])]
        missing = sorted(set(record[te]) - {f.stem for f in fs})
        if missing:
            if partial:
                continue
            raise SystemExit(f"fold {fi}: no features for {', '.join(missing)}")
        cfgs = {m: json.loads(g.config.iloc[0]) for m, g in pf[pf.fold == fi].groupby("model")}
        tr, _ = inner_split(group, tr_all, y)
        jobs_list.append((fi, str(group[te][0]), F, y, case, record, t0, tr_all, tr, te, fs,
                          cfgs, SAMPLED / name / "preds", out))
    if not jobs_list:
        raise SystemExit(f"{features}: no person with all recordings")
    print(f"{name}: {n} recordings, {len(jobs_list)} folds, {jobs} jobs", flush=True)

    (out / "probs").mkdir(parents=True, exist_ok=True)
    rows, fdiff, pdiff, counts = [], 0.0, {}, np.zeros(3, int)
    for fi, person, r, fd, pd_, *c in Parallel(n_jobs=jobs, return_as="generator_unordered")(
            delayed(run_fold)(*j) for j in jobs_list):
        rows += r
        fdiff = max(fdiff, fd)
        pdiff = {m: max(v, pdiff.get(m, 0.0)) for m, v in pd_.items()}
        counts += c
        print(f"  fold {fi:2d} {person:6s} {c[1]:6d} windows, features {fd:.1e}, "
              f"predictions {max(pd_.values()):.1e}", flush=True)
    pp = pd.DataFrame(rows).sort_values(["setting", "model", "fold", "seed"], kind="stable")
    pp.to_csv(out / "perperson.csv", index=False)
    fold = pp.groupby(["setting", "model", "fold"])[list(METRICS)].mean()   # seeds averaged
    g = fold.groupby(["setting", "model"])
    summ = g.mean().stack().rename("mean").to_frame().join(g.std().stack().rename("sd"))
    summ.index.names = ["setting", "model", "metric"]
    summ.reset_index().to_csv(out / "summary.csv", index=False)

    ok = fdiff <= FEATURE_TOL and max(pdiff.values()) <= PRED_TOL
    (out / "checks.json").write_text(json.dumps({
        "recordings": int(counts[0]), "windows": int(counts[1]),
        "ictal_windows": int(counts[2]), "folds": len(jobs_list),
        "max_feature_diff_from_corpus": fdiff, "max_prediction_diff_from_stored": pdiff,
        "passed": bool(ok), "env": runtime_env(), "elapsed_s": round(time.time() - t_start, 1)},
        indent=2), encoding="utf-8")
    for metric in ("f1_macro", "auprc", "sensitivity", "specificity", "precision"):
        print(f"\n{metric}")
        print(fold[metric].groupby(["model", "setting"]).mean().unstack()
              .loc[list(MODELS), list(SETTINGS)].round(3).to_string())
    print(f"\n{int(counts[1])} windows, {int(counts[2])} ictal; largest difference: features "
          f"{fdiff:.1e}, predictions {max(pdiff.values()):.1e}"
          + ("" if ok else "\nWARNING: above the tolerance, see checks.json"))
    print(f"saved: {out} ({time.time() - t_start:.0f} s)")
    return out


def stats(ds: str, pipeline: str) -> None:
    out = OUT / f"{ds}_{pipeline}"
    src = DEEP_FULL / f"{ds}_{pipeline}" / "perperson.csv"
    if not src.exists():
        print(f"no tests: {src} is missing (src/revision_full.py); add them with --stats")
        return
    new, deep = pd.read_csv(out / "perperson.csv"), pd.read_csv(src)
    a = new[new.setting == "full"].groupby("fold")[["person", "n", "n_ictal"]].first()
    b = deep[deep.setting == "full"].groupby("fold")[["person", "n", "n_ictal"]].first()
    if not a.astype(str).equals(b.astype(str)):
        raise SystemExit("the operators were not evaluated on the same persons and windows")
    both = pd.concat([deep[deep.model.isin(FUSION)], new])
    fold = both.groupby(["setting", "model", "fold"])[list(METRICS)].mean()
    r, tests = ratios(len(a))[0], []
    for setting in SETTINGS:
        for metric in ("f1_macro", "auprc"):
            v = fold.loc[setting][metric].unstack("model")
            block = [{"setting": setting, "metric": metric, "classical": c, "operator": f,
                      "mean_diff": (v[c] - v[f]).mean(),
                      "p_corrected": corrected_ttest(v[c].values, v[f].values, r)[1],
                      "delta_min": corrected_equivalence_bound(v[c].values, v[f].values, r)}
                     for c in NEW for f in FUSION]
            for t, h in zip(block, holm(np.array([t["p_corrected"] for t in block]))):
                t["p_holm"] = float(h)
                t["significant"] = bool(h < 0.05)
            tests += block
    t = pd.DataFrame(tests)
    t.round(4).to_csv(out / "tests.csv", index=False)
    print(t.groupby(["setting", "metric", "classical"], sort=False).agg(
        mean_diff=("mean_diff", "mean"), min_p_holm=("p_holm", "min"),
        significant=("significant", "sum")).round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS, required=True)
    ap.add_argument("--pipeline", default="P1", choices=["P0", "P1"])
    ap.add_argument("--features", type=Path, default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--stats", action="store_true", help="tests only, after a complete run")
    args = ap.parse_args()
    if not args.stats:
        run(args.dataset, args.pipeline,
            args.features or FEATURES / f"{args.dataset}_{args.pipeline}", args.jobs,
            args.partial)
    if not args.partial:
        stats(args.dataset, args.pipeline)


if __name__ == "__main__":
    main()
