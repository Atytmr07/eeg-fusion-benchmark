"""Window-level metrics on complete recordings, next to the sampled and prevalence-adjusted
estimates (revision item 1).

Three settings, the same saved models and the 0.5 threshold in each:
  sampled    the test windows of the submitted analysis (one ictal to four non-ictal)
  adjusted   the same windows, weighted per recording case and class so that each class counts
             as often as in the complete recordings
  full       every 10 s window of the held-out person's recordings (src/window_probs.py)
A metric is computed per held-out person and seed set, averaged over the five seed sets, and
then averaged over persons. Pooled values (all windows of all persons together) are written
separately, for the supplement. Operators are compared as in the primary analysis: corrected
paired t test over persons, Holm over the ten pairs of one setting and metric.

`shallow` is the logistic regression of the submitted analysis, refitted on its corpus (the
fitted model was not saved) and checked against its saved test predictions.

Usage:  python -m src.revision_full --dataset siena --pipeline P1
Output: results_v2/revision/full/<dataset>_<pipeline>/ (perperson.csv, summary.csv, pooled.csv,
        pairs.csv, checks.json)
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import baselines
from .chbmit_baselines import shallow_features
from .chbmit_corpus import CASES, leave_one_subject_out
from .chbmit_stats import FUSION, ratios
from .config import RESULTS_ROOT
from .datasets import corpus_builder
from .preprocess import PIPELINES, artifact_mask
from .run_queue import tag_for
from .siena import SUBJECTS
from .stats import corrected_ttest, holm
from .window_probs import OUT as PROBS

OUT = RESULTS_ROOT / "revision" / "full"
METRICS = ("f1_macro", "auprc", "balanced_accuracy", "sensitivity", "specificity", "precision",
           "auroc")
SETTINGS = ("sampled", "adjusted", "full")


def measure(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> dict:
    """Metrics at the 0.5 threshold with window weights. Precision without any alarm is 0."""
    w = np.ones(len(y)) if w is None else w
    hat = p > 0.5
    tp, fn = w[(y == 1) & hat].sum(), w[(y == 1) & ~hat].sum()
    fp, tn = w[(y == 0) & hat].sum(), w[(y == 0) & ~hat].sum()
    f1 = 2 * tp / (2 * tp + fp + fn)
    f0 = 2 * tn / (2 * tn + fp + fn) if tn + fp + fn else 0.0
    se, sp = tp / (tp + fn), tn / (tn + fp)
    return {"f1_macro": (f1 + f0) / 2, "auprc": average_precision_score(y, p, sample_weight=w),
            "balanced_accuracy": (se + sp) / 2, "sensitivity": se, "specificity": sp,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "auroc": roc_auc_score(y, p, sample_weight=w)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["chbmit", "siena"], required=True)
    ap.add_argument("--pipeline", default="P1", choices=list(PIPELINES))
    args = ap.parse_args()
    ds, pipe = args.dataset, PIPELINES[args.pipeline].for_dataset(args.dataset)
    src = PROBS / f"{ds}_{pipe.name}"
    if not (src / "meta.json").exists():
        raise SystemExit(f"{src} is not complete")
    n_rec = json.loads((src / "meta.json").read_text(encoding="utf-8"))["recordings"]
    files = sorted(src.glob("*.npz"))
    if len(files) != n_rec:
        raise SystemExit(f"{len(files)} recordings, expected {n_rec}")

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
    y, group, case = d["y"], d["group"], d["subject"].astype(str)
    F = shallow_features(d["X"])
    runs = [RESULTS_ROOT / ds / tag_for(pipe.name, r, "cuda") for r in range(5)]
    blend = [pd.read_csv(r / "perfold.csv").query("model == 'score'").set_index("fold").blend_w
             for r in runs]

    # Test windows of every fold: labels, case, features, probabilities (seed, model, window)
    test: dict[int, list] = {}
    dropped = 0
    for f in files:
        z = np.load(f)
        j = int(np.flatnonzero(z["is_test"])[0])
        # A recording scored only up to limit_s contributes the windows that end before it.
        keep = np.ones(len(z["y"]), bool)
        if not np.isnan(z["limit_s"]):
            keep = z["t0"] + 10 <= float(z["limit_s"]) + 1e-6
            dropped += int((~keep).sum())
        test.setdefault(int(z["folds"][j]), []).append(
            (z["y"][keep], np.full(keep.sum(), str(z["case"])), z["shallow"][keep],
             z["probs"][:, j][:, :, keep]))
    names = list(np.load(files[0])["models"])

    rows, pool, lr_diff, score_diff = [], [], 0.0, 0.0
    for fi, (_, tr, te) in enumerate(leave_one_subject_out(group)):
        person = str(group[te][0])
        yf, cf, Ff = (np.concatenate([t[i] for t in test[fi]]) for i in range(3))
        P = np.concatenate([t[3] for t in test[fi]], axis=2)
        tr = tr[ok[tr]]
        clf = baselines.make_clf().fit(F[tr], y[tr])
        w = np.empty(len(te))
        for c in set(case[te]):
            for k in (0, 1):
                m = (case[te] == c) & (y[te] == k)
                if m.any():
                    w[m] = ((cf == c) & (yf == k)).sum() / m.sum()
        for s, r in enumerate(runs):
            z = np.load(r / "preds" / f"fold{fi}.npz")
            if not np.array_equal(z["idx_te"], te):
                raise SystemExit(f"fold {fi}: test windows differ from the stored run")
            b = float(blend[s][fi])
            full = {m: P[s, names.index(m)].astype(float) for m in names if m in FUSION}
            full["score"] = (b * P[s, names.index("raw1d")].astype(float)
                             + (1 - b) * P[s, names.index("spec2d")])
            score_diff = max(score_diff, float(np.abs(
                b * z["raw1d"][:, 1] + (1 - b) * z["spec2d"][:, 1] - z["score"][:, 1]).max()))
            samp = {m: z[m][:, 1].astype(float) for m in FUSION}
            if s == 0:
                full["shallow"] = clf.predict_proba(Ff)[:, 1]
                q = z["shallow"]
                samp["shallow"] = (q[:, 1] if q.ndim == 2 else q).astype(float)
                lr_diff = max(lr_diff, float(np.abs(
                    clf.predict_proba(F[te])[:, 1] - samp["shallow"]).max()))
            for m in full:
                for name, a in (("sampled", (y[te], samp[m])), ("adjusted", (y[te], samp[m], w)),
                                ("full", (yf, full[m]))):
                    rows.append({"setting": name, "model": m, "person": person, "fold": fi,
                                 "seed_set": s, "n": len(a[0]), "n_ictal": int(a[0].sum()),
                                 **measure(*a)})
                    pool.append((name, m, s, *a, None)[:6])

    pp = pd.DataFrame(rows)
    out = OUT / f"{ds}_{pipe.name}"
    out.mkdir(parents=True, exist_ok=True)
    pp.to_csv(out / "perperson.csv", index=False)
    fold = pp.groupby(["setting", "model", "fold"])[list(METRICS)].mean()     # seed sets averaged
    g = fold.groupby(["setting", "model"])
    summ = g.mean().stack().rename("mean").to_frame().join(g.std().stack().rename("sd"))
    summ.index.names = ["setting", "model", "metric"]
    summ.reset_index().to_csv(out / "summary.csv", index=False)

    pr, n = [], pp.fold.nunique()
    for name in SETTINGS:
        for m in dict.fromkeys(q[:3] for q in pool if q[0] == name):
            part = [q for q in pool if q[:3] == m]
            ww = None if part[0][5] is None else np.concatenate([q[5] for q in part])
            pr.append({"setting": name, "model": m[1], "seed_set": m[2],
                       **measure(np.concatenate([q[3] for q in part]),
                                 np.concatenate([q[4] for q in part]), ww)})
    pd.DataFrame(pr).groupby(["setting", "model"])[list(METRICS)].mean().reset_index().to_csv(
        out / "pooled.csv", index=False)

    tests = []
    for name in SETTINGS:
        for metric in ("f1_macro", "auprc"):
            v = fold.loc[name][metric].unstack("model")
            block = [{"setting": name, "metric": metric, "a": a, "b": b,
                      "mean_diff": (v[a] - v[b]).mean(),
                      "p": corrected_ttest(v[a].values, v[b].values, ratios(n)[0])[1]}
                     for a, b in combinations(FUSION, 2)]
            for t, h in zip(block, holm(np.array([t["p"] for t in block]))):
                t["p_holm"] = float(h)
            tests += block
    pairs = pd.DataFrame(tests)
    pairs.to_csv(out / "pairs.csv", index=False)

    one = pp[(pp.setting == "full") & (pp.model == "late") & (pp.seed_set == 0)]
    checks = {"recordings": len(files), "windows": int(one.n.sum()),
              "ictal_windows": int(one.n_ictal.sum()), "windows_after_limit_dropped": dropped,
              "logistic_regression_max_diff_from_saved": lr_diff,
              "score_fusion_max_diff_from_saved": score_diff}
    (out / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks))
    for metric in METRICS:
        print(f"\n{metric}")
        print(fold[metric].groupby(["model", "setting"]).mean().unstack()[list(SETTINGS)]
              .round(3).to_string())
    print(pairs.groupby(["setting", "metric"]).p_holm.min().round(3).to_string())


if __name__ == "__main__":
    main()
