"""Alarm thresholds chosen on validation persons, temporal post-processing, FROC and latency
(revision item 2). Uses the window probabilities of src/window_probs.py.

These analyses are separate from the controlled benchmark, whose threshold stays 0.5.

Post-processing, causal in every case:
  none    a window is flagged if its probability exceeds the threshold
  2cons   ... if it and the window before it do
  2of3    ... if at least two of it and the two windows before it do
An alarm can be raised only when the window that completes the rule has ended.

Threshold: for each fold, seed set, model and rule, the lowest value of the grid from which
upwards the false alarms per hour, pooled over the fold's validation persons, stay at or
below the target (0.5 or 1 per hour). If no value reaches the target, the highest value is
used and the case is counted. The test person plays no part.

Events are scored as in src/events.py (SzCORE any-overlap: 30 s before and 60 s after a
seizure tolerated, events less than 90 s apart merged, longer than 5 min split).
Latency runs from the annotated onset to the end of the first flagged window that ends after
the onset and starts less than 60 s after the seizure. Seizures without such a window have no
latency, also if an alarm before the onset counts as a detection. The share of seizures at
whose onset an alarm was already on is given, because their latency is not a reaction.

`lr_inner` is the logistic regression fitted on the inner training persons only: the
submitted one was fitted on the validation persons too, so no threshold could be chosen on
them.

Usage:  python -m src.revision_alarms --self-test
        python -m src.revision_alarms --dataset siena --pipeline P1 [--jobs 3]
Where the window probabilities were stored for the test persons only (P2 to P5), no threshold
can be chosen; only the prespecified 0.5 is then evaluated with each rule (counts.csv.gz, froc.csv, fixed.csv, pairs_fixed.csv, checks.json).
Output: results_v2/revision/alarms/<dataset>_<pipeline>/ (counts.csv.gz, fixed.csv, froc.csv,
        targets_perperson.csv (with the chosen thresholds), targets.csv, latency.csv, pairs.csv,
        pairs_fixed.csv,
        checks.json)
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from . import baselines
from .chbmit_baselines import shallow_features
from .chbmit_corpus import CASES, leave_one_subject_out
from .chbmit_run import inner_split
from .chbmit_stats import FUSION, ratios
from .config import RESULTS_ROOT
from .datasets import corpus_builder
from .preprocess import PIPELINES, artifact_mask
from .run_queue import tag_for
from .siena import SUBJECTS
from .stats import corrected_ttest, holm
from .window_probs import OUT as PROBS

OUT = RESULTS_ROOT / "revision" / "alarms"
GRID = np.round(np.concatenate([np.arange(0.05, 0.96, 0.05), [0.97, 0.99, 0.995]]), 3)
RULES = ("none", "2cons", "2of3")
TARGETS = (0.5, 1.0)
WIN, BEFORE, AFTER, GAP, LONGEST = 10, 30, 60, 90, 300


def flag(pos: np.ndarray, rule: str) -> np.ndarray:
    """Windows at whose end an alarm is on. pos: consecutive windows above the threshold."""
    if rule == "none":
        return pos
    a = np.concatenate([[False], pos[:-1]])
    if rule == "2cons":
        return pos & a
    b = np.concatenate([[False, False], pos[:-2]])[:len(pos)]
    return (pos.astype(int) + a + b) >= 2


def merge(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted intervals; those less than GAP seconds apart become one."""
    if len(start) < 2:
        return start, end
    new = np.flatnonzero(start[1:] - end[:-1] >= GAP) + 1
    return start[np.r_[0, new]], end[np.r_[new - 1, len(end) - 1]]


def split(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = np.maximum(np.ceil((end - start) / LONGEST).astype(int), 1)
    s = np.repeat(start, k) + LONGEST * np.concatenate([np.arange(i) for i in k] or [[]])
    return s, np.minimum(s + LONGEST, np.repeat(end, k))


def reference(seizures: np.ndarray, n: int):
    """Merged reference events, and the same split and extended by the tolerances."""
    z = seizures[np.argsort(seizures[:, 0])] if len(seizures) else np.zeros((0, 2))
    m = merge(np.floor(z[:, 0]), np.minimum(np.ceil(z[:, 1]), n))
    s, e = split(*m)
    return m, (np.maximum(s - BEFORE, 0), np.minimum(e + AFTER, n))


def score(t0: np.ndarray, on: np.ndarray, ext, n: int) -> tuple[int, int, np.ndarray]:
    """Detected reference events, false alarms, and which reference events were detected."""
    s = t0[on]
    hs, he = split(*merge(s, np.minimum(s + WIN, n)))
    hit = (hs[:, None] < ext[1][None]) & (he[:, None] > ext[0][None])
    det = hit.any(0)
    return int(det.sum()), int((~hit.any(1)).sum()), det


def latency(t0: np.ndarray, on: np.ndarray, ref) -> list[tuple[float, bool]]:
    """Per merged reference event: seconds from onset to the alarm (NaN if none), and whether
    the window that was running at the onset followed directly on a flagged one."""
    s = t0[on]
    out = []
    for a, b in zip(*ref):
        k = np.flatnonzero((s + WIN > a) & (s < b + AFTER))
        before = bool(((s + WIN <= a) & (s + 2 * WIN > a)).any())
        out.append((float(s[k[0]] + WIN - a) if len(k) else np.nan, before))
    return out


def one_file(job) -> tuple[list, list]:
    """Counts of one recording for every fold, seed set, model, rule and threshold."""
    path, blend, clfs = job
    z = np.load(path)
    if not np.isnan(z["limit_s"]):
        raise SystemExit(f"{path.name}: scored length cut, not handled here")
    t0, hours, names = z["t0"].astype(float), float(z["hours"]), list(z["models"])
    # Rules need consecutive windows
    assert np.allclose(np.diff(t0), WIN), path.name
    n = int(np.floor(hours * 3600 + 1e-6))
    ref, ext = reference(z["seizures"], n)
    P, rows, lat = z["probs"], [], []
    for j, (fi, is_test) in enumerate(zip(z["folds"].tolist(), z["is_test"].tolist())):
        for r in range(P.shape[0]):
            w = blend[r][fi]
            p = {m: P[r, j, names.index(m)] for m in FUSION if m != "score"}
            p["score"] = (w * P[r, j, names.index("raw1d")].astype(float)
                          + (1 - w) * P[r, j, names.index("spec2d")])
            if r == 0:
                p["lr_inner"] = clfs[fi].predict_proba(z["shallow"])[:, 1]
            for m, v in p.items():
                for g, thr in enumerate(GRID):
                    pos = v > thr
                    for rule in RULES:
                        on = flag(pos, rule)
                        tp, fp, _ = score(t0, on, ext, n)
                        rows.append((path.stem, str(z["case"]), fi, is_test, r, m, rule, g,
                                     len(ext[0]), tp, fp, hours))
                        if is_test:
                            for i, (sec, before) in enumerate(latency(t0, on, ref)):
                                lat.append((path.stem, fi, r, m, rule, g, i, sec, before))
    return rows, lat


def self_test() -> None:
    """The interval scoring against the SzCORE library, on random recordings."""
    from .chbmit import Seizure
    from .events import masks_1hz, score_events
    rng = np.random.default_rng(0)
    for i in range(1500):
        n = int(rng.integers(100, 6000))
        t0 = np.arange(0, n - WIN + 1, WIN, float)
        pos = rng.random(len(t0)) < rng.choice([0, .01, .05, .2, .6, 1])
        if i % 2:                                        # long runs as well as single windows
            pos = np.convolve(pos, np.ones(int(rng.integers(1, 50))))[:len(t0)] > 0
        zs = []
        for a in np.sort(rng.uniform(0, n - 5, int(rng.integers(0, 5)))):
            zs.append((a, min(n, a + rng.choice([4, 30, 90, 700]) * rng.uniform(.5, 1.5))))
        zs = np.array(zs).reshape(-1, 2)
        ends = np.maximum.accumulate(zs[:, 1]) if len(zs) else []
        zs = np.array([[a, b] for (a, _), b in zip(zs, ends)]).reshape(-1, 2)
        on = flag(pos, RULES[i % 3])
        want = score_events(*masks_1hz(n, [Seizure("", a, b) for a, b in zs], t0, on))
        _, ext = reference(zs, n)
        tp, fp, _ = score(t0, on, ext, n)
        assert (len(ext[0]), tp, fp) == want, (i, n, zs, (len(ext[0]), tp, fp), want)
    p = np.array([0, 1, 1, 0, 1, 0, 0, 1], bool)
    assert flag(p, "2cons").tolist() == [0, 0, 1, 0, 0, 0, 0, 0]
    assert flag(p, "2of3").tolist() == [0, 0, 1, 1, 1, 0, 0, 0]
    ref = (np.array([25.]), np.array([60.]))
    t = np.arange(0, 80, 10.)
    # second window (20 to 30 s) completes the rule after the onset at 25 s
    assert latency(t, flag(np.array([0, 1, 1, 1, 0, 0, 0, 0], bool), "2cons"), ref) == [(5., False)]
    assert latency(t, np.array([1, 1, 0, 0, 0, 1, 0, 0], bool), ref) == [(35., True)]
    print("self-test passed: 1500 recordings scored as by the SzCORE library")


def fixed_pairs(t: pd.DataFrame) -> pd.DataFrame:
    """Operator pairs at the prespecified threshold of 0.5, per rule and metric: corrected
    paired test over persons (seed sets averaged), Holm over the ten pairs. t: counts of the
    test persons at 0.5, one row per fold, seed set, model and rule."""
    t = t.assign(sensitivity=t.detected / t.events, fa_per_hour=t.false_alarms / t.hours)
    pp = t.groupby(["rule", "model", "fold"])[["sensitivity", "fa_per_hour"]].mean()
    tests = []
    for rule in RULES:
        for metric in ("sensitivity", "fa_per_hour"):
            v = pp.loc[rule][metric].unstack("model")
            block = [{"threshold": 0.5, "rule": rule, "metric": metric, "a": a, "b": b,
                      "mean_diff": (v[a] - v[b]).mean(),
                      "p": corrected_ttest(v[a].values, v[b].values, ratios(len(v))[0])[1]}
                     for a, b in combinations(FUSION, 2)]
            for q, h in zip(block, holm(np.array([q["p"] for q in block]))):
                q["p_holm"] = float(h)
            tests += block
    return pd.DataFrame(tests)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dataset", choices=["chbmit", "siena"])
    ap.add_argument("--pipeline", default="P1", choices=list(PIPELINES))
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    ds, pipe = args.dataset, PIPELINES[args.pipeline].for_dataset(args.dataset)
    src = PROBS / f"{ds}_{pipe.name}"
    if not (src / "meta.json").exists():
        raise SystemExit(f"{src} is not complete")
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    files = sorted(src.glob("*.npz"))
    if len(files) != meta["recordings"]:
        raise SystemExit("needs all recordings")

    d = corpus_builder(ds)(subjects=list(CASES if ds == "chbmit" else SUBJECTS), verbose=False,
                           signal_fn=pipe.apply_signal if pipe.has_signal_steps else None,
                           signal_tag=pipe.signal_tag)
    # P4: the same training windows are left out as in the submitted analysis (rule on the
    # unfiltered signal); test and validation windows are all kept.
    ok = np.ones(len(d["y"]), bool)
    if pipe.reject:
        ok = ~artifact_mask(corpus_builder(ds)(
            subjects=list(CASES if ds == "chbmit" else SUBJECTS), verbose=False)["X"])
        print(f"{int((~ok).sum())} windows not used for training")
    F, y, group, clfs, person = shallow_features(d["X"]), d["y"], d["group"], {}, {}
    for fi, (_, tr, te) in enumerate(leave_one_subject_out(group)):
        inner = inner_split(group, tr, y)[0]
        inner = inner[ok[inner]]
        clfs[fi], person[fi] = baselines.make_clf().fit(F[inner], y[inner]), str(group[te][0])
    del d
    runs = [RESULTS_ROOT / ds / tag_for(pipe.name, r, "cuda") for r in range(5)]
    blend = [pd.read_csv(r / "perfold.csv").query("model == 'score'").set_index("fold")
             .blend_w.to_dict() for r in runs]
    rows, lat = [], []
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, (a, b) in enumerate(pool.map(one_file, [(f, blend, clfs) for f in files]), 1):
            rows += a
            lat += b
            if i % 50 == 0:
                print(f"{i}/{len(files)}", flush=True)
    key = ["fold", "seed_set", "model", "rule", "g"]
    c = pd.DataFrame(rows, columns=["recording", "case", "fold", "is_test", "seed_set", "model",
                                    "rule", "g", "events", "detected", "false_alarms", "hours"])
    lat = pd.DataFrame(lat, columns=["recording", *key, "event", "latency_s", "on_before"])
    out = OUT / f"{ds}_{pipe.name}"
    out.mkdir(parents=True, exist_ok=True)
    num = ["events", "detected", "false_alarms", "hours"]
    test = c[c.is_test].groupby(key)[num].sum()
    val = c[~c.is_test].groupby(key)[num].sum()
    parts = {"test": test} if meta["test_only"] else {"test": test, "validation": val}
    allc = pd.concat(parts, names=["part"]).reset_index()
    allc.insert(6, "threshold", GRID[allc.pop("g")])
    allc.to_csv(out / "counts.csv.gz", index=False)

    # Check: threshold 0.5 without a rule is the submitted event analysis
    g05 = int(np.flatnonzero(GRID == 0.5)[0])
    old = pd.concat([pd.read_csv(r / "events" / "perperson.csv").assign(seed_set=i)
                     for i, r in enumerate(runs)])
    old = old[old.model.isin(FUSION)]
    new = test.xs(("none", g05), level=("rule", "g")).reset_index()
    j = old.merge(new, on=["fold", "seed_set", "model"], suffixes=("_old", ""))
    checks = {"compared_with_submitted": len(j),
              "event_counts_differ": int((j.events != j.seizure_events).sum()),
              "detected_differ": int((j.detected != j.detected_old).sum()),
              "false_alarms_differ": int((j.false_alarms != j.false_alarms_old).sum()),
              "largest_false_alarm_difference": int((j.false_alarms - j.false_alarms_old).abs().max()),
              "false_alarms_total": [int(j.false_alarms_old.sum()), int(j.false_alarms.sum())]}

    def rates(t: pd.DataFrame, by: list[str]) -> pd.DataFrame:
        """Pooled rates per seed set, then the mean over seed sets."""
        s = t.groupby([*by, "seed_set"])[num].sum()
        s["sensitivity"], s["fa_per_hour"] = s.detected / s.events, s.false_alarms / s.hours
        return s.groupby(by)[["sensitivity", "fa_per_hour"]].mean()

    froc = rates(test, ["model", "rule", "g"]).reset_index()
    froc.insert(2, "threshold", GRID[froc.pop("g")])
    froc.to_csv(out / "froc.csv", index=False)
    froc[froc.threshold == 0.5].to_csv(out / "fixed.csv", index=False)
    fixed_pairs(test.xs(g05, level="g").reset_index()).to_csv(out / "pairs_fixed.csv", index=False)
    if meta["test_only"]:
        # No predictions for the validation persons, so no threshold can be chosen
        (out / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
        print(json.dumps(checks))
        print(froc[froc.threshold == .5].round(3).to_string(index=False))
        return

    # Threshold per fold, seed set, model and rule, from the validation persons
    val = val.assign(fa=val.false_alarms / val.hours)
    chosen = []
    for k, b in val.groupby(key[:-1]):
        fa = b.reset_index().sort_values("g").fa.to_numpy()
        for target in TARGETS:
            above = np.flatnonzero(fa > target)
            g = 0 if not len(above) else above[-1] + 1
            chosen.append((*k, target, min(g, len(GRID) - 1), g == len(GRID)))
    ch = pd.DataFrame(chosen, columns=[*key[:-1], "target", "g", "not_reached"])
    ch = ch.merge(val.reset_index()[[*key, "fa"]].rename(columns={"fa": "validation_fa_per_hour"}),
                  on=key).merge(test.reset_index(), on=key)
    ch["person"], ch["threshold"] = ch.fold.map(person), GRID[ch.g]
    ch["sensitivity"], ch["fa_per_hour"] = ch.detected / ch.events, ch.false_alarms / ch.hours
    ch.drop(columns="g").to_csv(out / "targets_perperson.csv", index=False)
    L = lat.merge(ch[[*key, "target"]], on=key)
    by = ["target", "rule", "model"]
    t = rates(ch, by).add_suffix("_pooled")
    pp = ch.groupby([*by, "fold"])[["sensitivity", "fa_per_hour", "validation_fa_per_hour"]].mean()
    t = t.join(pp.groupby(by).mean().add_suffix("_person_mean"))
    t["fa_per_hour_person_median"] = pp.groupby(by).fa_per_hour.median()
    t["share_persons_within_target"] = ch.assign(ok=ch.fa_per_hour <= ch.target).groupby(by).ok.mean()
    t["share_target_not_reached"] = ch.groupby(by).not_reached.mean()
    t["median_threshold"] = ch.groupby(by).threshold.median()

    def lat_table(x: pd.DataFrame, by: list[str]) -> pd.DataFrame:
        q = x.dropna(subset="latency_s").groupby(by).latency_s
        return pd.DataFrame({"latency_median_s": q.median(), "latency_q25_s": q.quantile(.25),
                             "latency_q75_s": q.quantile(.75), "alarms_with_latency": q.size(),
                             "share_alarm_on_before_onset":
                                 x.dropna(subset="latency_s").groupby(by).on_before.mean()})
    t = t.join(lat_table(L, by))
    t.to_csv(out / "targets.csv")
    fl = lat_table(lat, ["model", "rule", "g"]).reset_index()
    fl.insert(2, "threshold", GRID[fl.pop("g")])
    fl.to_csv(out / "latency.csv", index=False)

    tests, r = [], ratios(len(person))[0]
    for (target, rule), b in pp.groupby(level=["target", "rule"]):
        for metric in ("sensitivity", "fa_per_hour"):
            v = b[metric].unstack("model").droplevel(["target", "rule"])
            block = [{"target": target, "rule": rule, "metric": metric, "a": m1, "b": m2,
                      "mean_diff": (v[m1] - v[m2]).mean(),
                      "p": corrected_ttest(v[m1].values, v[m2].values, r)[1]}
                     for m1, m2 in combinations(FUSION, 2)]
            for q, h in zip(block, holm(np.array([q["p"] for q in block]))):
                q["p_holm"] = float(h)
            tests += block
    pd.DataFrame(tests).to_csv(out / "pairs.csv", index=False)
    (out / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks))
    print(froc[froc.threshold == .5].round(3).to_string(index=False))
    print(t.round(2).to_string())
    print(pd.DataFrame(tests).groupby(["target", "rule", "metric"]).p_holm.min().round(3).to_string())


if __name__ == "__main__":
    main()
