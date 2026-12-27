"""Classical machine-learning baselines for the revision: SVM, random forest, XGBoost.

The features are the 126 of the existing shallow baseline (src/chbmit_baselines.py: seven
per channel), the corpus, the windows and the leave-one-subject-out folds are those of the
benchmark. Unlike the original logistic regression, which was fitted on every training
person of a fold, these models see exactly what the deep models see: they are fitted on the
fold's inner training persons (src/chbmit_run.py: inner_split), and the validation persons
serve model selection only. The held-out person enters neither.

Models:
  shallow      the original baseline, refitted here: logistic regression, C = 1, fitted on
               training and validation persons together. It must reproduce the stored values.
  lr_inner     the same model fitted on the inner training persons only, so the difference
               from `shallow` is the effect of the additional persons
  lr_tuned, svm, rf, xgb
               logistic regression, RBF support vector machine, random forest and XGBoost,
               each with the same tuning budget of 12 configurations. The configuration with
               the highest macro F1 on the validation persons is used (ties: higher AUPRC,
               then the first in the list); it is not refitted on the validation persons.

All models weight the classes inversely to their frequency, as the deep models' loss does,
and use the 0.5 decision threshold. The SVM has no probabilities: its decision value is
passed through a sigmoid, which keeps the ranking (AUPRC) and makes 0.5 its own decision
boundary, but is not a calibrated probability, so its Brier score is not comparable.
Random forest and XGBoost depend on a seed: tuning uses one seed, and the selected
configuration is then fitted with five, whose results are averaged per fold as the seed sets
of the deep models are.

Nothing is written into the original runs.

Usage:  python -m src.revision_baselines --dataset chbmit --pipeline P1 --jobs 4
        python -m src.revision_baselines --stats        # after the runs
Output: results_v2/revision/baselines/<dataset>_<pipeline>/ (perfold.csv, tuning.csv,
        preds/fold<k>.npz, meta.json); with --stats: summary.csv, tests.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

from . import baselines
from .chbmit_baselines import shallow_features
from .chbmit_corpus import CASES, leave_one_subject_out
from .chbmit_run import inner_split
from .config import RESULTS_ROOT, fold_seed, runtime_env
from .datasets import DATASETS, corpus_builder
from .evaluate import metrics
from .preprocess import PIPELINES
from .siena import SUBJECTS

OUT = RESULTS_ROOT / "revision" / "baselines"
SEEDS = 5
N_FEATURES = 126
ALL_SUBJECTS = {"chbmit": list(CASES), "siena": list(SUBJECTS)}

# Twelve configurations each. gamma is given relative to scikit-learn's "scale" default,
# which is 1 / 126 for standardised features.
GRIDS = {
    "lr_tuned": [{"C": float(c)} for c in np.logspace(-4, 1.5, 12)],
    "svm": [{"C": c, "gamma": g / N_FEATURES} for c in (0.1, 1.0, 10.0, 100.0)
            for g in (0.1, 0.3, 1.0)],
    "rf": [{"min_samples_leaf": n, "max_features": f} for n in (1, 5, 10, 20)
           for f in ("sqrt", 0.2, 0.4)],
    "xgb": [{"max_depth": d, "learning_rate": r, "n_estimators": n} for d in (2, 4, 6)
            for r in (0.03, 0.1) for n in (200, 600)],
}
SEEDED = ("rf", "xgb")
NEW = ("lr_inner", *GRIDS)
MODELS = ("shallow", *NEW)


def make(name: str, cfg: dict, y: np.ndarray, seed: int = 0):
    if name in ("lr_inner", "shallow"):
        return baselines.make_clf()
    if name == "lr_tuned":
        return make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=5000, class_weight="balanced", **cfg))
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced",
                                                   cache_size=500, **cfg))
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=1,
                                      random_state=seed, **cfg)
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(objective="binary:logistic", tree_method="hist", subsample=0.8,
                             colsample_bytree=0.8, n_jobs=1, random_state=seed,
                             scale_pos_weight=float((y == 0).sum() / (y == 1).sum()), **cfg)
    raise ValueError(name)


def p_ictal(clf, X: np.ndarray) -> np.ndarray:
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1].astype(np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(clf.decision_function(X), -50, 50)))


def evaluate(y: np.ndarray, p: np.ndarray) -> dict:
    return metrics(y, np.stack([1 - p, p], axis=1), 2) | {
        "auprc": average_precision_score(y, p)}


def tune(name: str, F: np.ndarray, y: np.ndarray, tr, va, fold: int) -> tuple[dict, list[dict]]:
    """The configuration with the best validation macro F1. No test window is seen."""
    seed = fold_seed(20260727, 0, fold, name)
    log = []
    for i, cfg in enumerate(GRIDS[name]):
        p = p_ictal(make(name, cfg, y[tr], seed).fit(F[tr], y[tr]), F[va])
        log.append({"fold": fold, "model": name, "config": i, "params": json.dumps(cfg),
                    "val_f1": f1_score(y[va], p > 0.5, average="macro"),
                    "val_auprc": average_precision_score(y[va], p)})
    best = max(log, key=lambda r: (r["val_f1"], r["val_auprc"], -r["config"]))
    for r in log:
        r["selected"] = r is best
    return GRIDS[name][best["config"]], log


def run_fold(fold: int, F: np.ndarray, y: np.ndarray, group: np.ndarray,
             tr_all: np.ndarray, te: np.ndarray):
    tr, va = inner_split(group, tr_all, y)
    if set(group[tr]) & set(group[va]) or set(group[te]) & set(group[tr_all]):
        raise SystemExit(f"fold {fold}: a person is in two partitions")
    rows, log, probs = [], [], {}
    for name in MODELS:
        t0 = time.time()
        cfg: dict = {}
        if name in GRIDS:
            cfg, tl = tune(name, F, y, tr, va, fold)
            log += tl
        t_tune = time.time() - t0
        fit_on = tr_all if name == "shallow" else tr
        for s in range(SEEDS if name in SEEDED else 1):
            t0 = time.time()
            clf = make(name, cfg, y[fit_on], fold_seed(20260727, s, fold, name))
            p = p_ictal(clf.fit(F[fit_on], y[fit_on]), F[te])
            probs[f"{name}_s{s}" if name in SEEDED else name] = p.astype(np.float32)
            rows.append(evaluate(y[te], p) | {
                "model": name, "seed": s, "fold": fold,
                "test_subjects": ",".join(sorted(set(group[te]))), "n_train": len(fit_on),
                "n_test": len(te), "n_test_ictal": int(y[te].sum()),
                "config": json.dumps(cfg), "tune_s": round(t_tune, 2),
                "fit_s": round(time.time() - t0, 2)})
    return fold, rows, log, probs, te


def run(dataset: str, pipeline: str, jobs: int, limit: int | None) -> None:
    out = OUT / f"{dataset}_{pipeline}"
    pipe = PIPELINES[pipeline].for_dataset(dataset)
    if pipe.reject:
        raise SystemExit("P4 rejects training windows; not wired up here")
    t_start = time.time()
    d = corpus_builder(dataset)(subjects=ALL_SUBJECTS[dataset], verbose=False,
                                signal_fn=pipe.apply_signal if pipe.has_signal_steps else None,
                                signal_tag=pipe.signal_tag)
    y, group = d["y"], d["group"]
    F = shallow_features(d["X"])
    if F.shape[1] != N_FEATURES or not np.isfinite(F).all():
        raise SystemExit(f"features {F.shape}, finite: {np.isfinite(F).all()}")
    splits = list(leave_one_subject_out(group))[:limit]
    print(f"{dataset} {pipeline}: {F.shape} features, {len(splits)} folds, {jobs} jobs", flush=True)

    # The corpus and folds must be those of the stored runs: same test windows, same labels.
    stored = RESULTS_ROOT / dataset / f"loso_{pipeline}_cuda" / "preds"
    for fi, (_, _, te) in enumerate(splits):
        z = np.load(stored / f"fold{fi}.npz")
        if not (np.array_equal(z["idx_te"], te) and np.array_equal(z["y_te"], y[te])):
            raise SystemExit(f"fold {fi}: test windows differ from the stored run")

    done = Parallel(n_jobs=jobs, return_as="generator_unordered")(
        delayed(run_fold)(fi, F, y, group, tr, te) for fi, (_, tr, te) in enumerate(splits))
    rows, log = [], []
    (out / "preds").mkdir(parents=True, exist_ok=True)
    for fi, r, l, probs, te in done:
        rows += r
        log += l
        np.savez(out / "preds" / f"fold{fi}.npz", idx_te=te, y_te=y[te], **probs)
        best = pd.DataFrame(r).groupby("model").f1_macro.mean()
        print(f"  fold {fi:2d} {r[0]['test_subjects']:12s} " +
              " ".join(f"{m}={best[m]:.3f}" for m in MODELS), flush=True)
    df = pd.DataFrame(rows).sort_values(["fold", "model", "seed"], kind="stable")
    df.to_csv(out / "perfold.csv", index=False)
    pd.DataFrame(log).sort_values(["fold", "model", "config"], kind="stable").to_csv(
        out / "tuning.csv", index=False)

    # The refitted original baseline against the stored one.
    old = pd.read_csv(stored.parent / "perfold.csv").query("model == 'shallow'")
    m = df.query("model == 'shallow'").merge(old, on="fold", suffixes=("", "_old"))
    diff = float((m.f1_macro - m.f1_macro_old).abs().max())
    import xgboost
    (out / "meta.json").write_text(json.dumps({
        "dataset": dataset, "pipeline": pipe.describe(), "grids": GRIDS, "seeds": SEEDS,
        "folds": len(splits), "shallow_max_abs_f1_diff_from_stored": diff,
        "env": runtime_env() | {"xgboost": xgboost.__version__},
        "elapsed_s": round(time.time() - t_start, 1)}, indent=2), encoding="utf-8")
    print(f"original baseline refitted: largest macro F1 difference from the stored run "
          f"{diff:.4f}\nsaved: {out} ({time.time() - t_start:.0f} s)")


def stats() -> None:
    """Every classical model against the five operators: corrected paired t test, Holm over
    all comparisons of one dataset, pipeline and metric, equivalence at 0.05."""
    from .chbmit_stats import ratios
    from .controls_stats import FUSION
    from .stats import corrected_equivalence_bound, corrected_ttest, holm

    summ, tests = [], []
    for d in sorted(p for p in OUT.iterdir() if (p / "perfold.csv").exists()):
        ds, pipe = d.name.split("_")
        new = pd.read_csv(d / "perfold.csv")
        # The deep models' fold values over the five stored seed sets, same metrics.
        deep = []
        for tag in [f"loso_{pipe}_cuda", *(f"loso_{pipe}_r{r}_cuda" for r in range(1, 5))]:
            for f in sorted((RESULTS_ROOT / ds / tag / "preds").glob("fold*.npz")):
                z = np.load(f)
                for m in FUSION:
                    p = z[m]
                    p = p[:, 1] if p.ndim == 2 else p
                    deep.append(evaluate(z["y_te"], p.astype(np.float64)) | {
                        "model": m, "seed": tag, "fold": int(f.stem[4:])})
        both = pd.concat([pd.DataFrame(deep), new])
        n_folds = both.fold.nunique()
        for metric in ("f1_macro", "auprc"):
            y = both.pivot_table(index="fold", columns="model", values=metric)  # seed means
            if y.isna().any().any():
                raise SystemExit(f"{d.name}: incomplete folds")
            for m in (*FUSION, *MODELS):
                summ.append({"dataset": ds, "pipeline": pipe, "metric": metric, "model": m,
                             "mean": y[m].mean(), "sd": y[m].std(ddof=1), "folds": n_folds})
            r = ratios(n_folds)[0]
            block = [{"dataset": ds, "pipeline": pipe, "metric": metric, "classical": c,
                      "operator": f, "mean_diff": (y[c] - y[f]).mean(),
                      "p_corrected": corrected_ttest(y[c].values, y[f].values, r)[1],
                      "delta_min": corrected_equivalence_bound(y[c].values, y[f].values, r)}
                     for c in NEW for f in FUSION]
            for b, h in zip(block, holm(np.array([b["p_corrected"] for b in block]))):
                b["p_holm"] = float(h)
                b["significant"] = bool(h < 0.05)
                b["equivalent_005"] = bool(b["delta_min"] <= 0.05)
            tests += block
    s, t = pd.DataFrame(summ), pd.DataFrame(tests)
    s.round(4).to_csv(OUT / "summary.csv", index=False)
    t.round(4).to_csv(OUT / "tests.csv", index=False)
    wide = s.assign(v=s["mean"].map("{:.3f}".format) + " (" + s["sd"].map("{:.3f}".format) + ")")
    wide = wide.pivot(index="model", columns=["dataset", "pipeline", "metric"], values="v")
    print(wide.loc[[*FUSION, *MODELS]].to_string())
    g = t.groupby(["dataset", "pipeline", "metric", "classical"], sort=False)
    print(g.agg(mean_diff=("mean_diff", "mean"), min_p_raw=("p_corrected", "min"),
                min_p_holm=("p_holm", "min"), significant=("significant", "sum"),
                equivalent=("equivalent_005", "sum")).round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--pipeline", default="P1", choices=["P0", "P1"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit-folds", type=int, default=None)
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()
    if args.stats:
        stats()
    elif args.dataset:
        run(args.dataset, args.pipeline, args.jobs, args.limit_folds)
    else:
        ap.error("--dataset or --stats")


if __name__ == "__main__":
    main()
