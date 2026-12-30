"""Transfer between the datasets in both directions, and with fewer training subjects
(revision item 3). Uses the runs of src/revision_train.py --exp reverse and --exp reduced and
the submitted runs; no training.

  forward   trained on all CHB-MIT subjects, tested on Siena (submitted; nine pipelines x
            five seed sets)
  reverse   trained on all Siena subjects, tested on CHB-MIT (same design)
  reduced   trained on 14 randomly chosen CHB-MIT subjects, tested on Siena (P1, three
            selections x five seed sets)

A transfer run trains each operator once and tests it on every subject of the other dataset,
so there are no folds and the corrected test of the main analysis does not apply. Operators
are compared with a paired test in which both the test subjects and the training runs (seed
sets) are random: the variance of the mean difference is (MSperson + MSseed - MSresidual) /
(n subjects x n seed sets), not below the larger of the two, with Satterthwaite degrees of
freedom. Holm correction over the ten pairs of a direction, pipeline and metric. The
training subjects are the same in every run of a direction, so no test covers their choice.

Output (results_v2/revision/transfer/): perperson.csv, summary.csv, pairs.csv, first.csv,
tau.csv, reduced.csv, reduced_ranks.csv, training.csv
and results_v2/revision/figures/transfer.png, .pdf

Usage: python -m src.revision_transfer [--self-test]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.metrics import average_precision_score

from .chbmit_stats import FUSION
from .config import RESULTS_ROOT
from .evaluate import metrics
from .multiverse import PIPELINE_ORDER
from .run_queue import tag_for
from .stats import holm

REV = RESULTS_ROOT / "revision"
OUT = REV / "transfer"
MODELS = ("raw1d", "spec2d", *FUSION)
METRICS = ("f1_macro", "auprc", "balanced_accuracy", "sensitivity", "specificity", "auc")
N_FOLDS = {"chbmit": 23, "siena": 14}


def measure(y: np.ndarray, p: np.ndarray) -> dict:
    m = metrics(y, np.stack([1 - p, p], axis=1), 2)
    return {"f1_macro": m["f1_macro"], "auprc": average_precision_score(y, p),
            "balanced_accuracy": m["recall_macro"], "sensitivity": m["recall_c1"],
            "specificity": m["recall_c0"], "auc": m["auc"]}


def crossed_test(d: np.ndarray) -> tuple[float, float, float, float]:
    """Mean of d (subjects x runs), its standard error with both factors random, degrees of
    freedom and two-sided p."""
    n, s = d.shape
    mean, a, b = d.mean(), d.mean(1), d.mean(0)
    mp, ms = s * a.var(ddof=1), n * b.var(ddof=1)
    me = ((d - a[:, None] - b[None] + mean) ** 2).sum() / ((n - 1) * (s - 1))
    v = mp + ms - me
    df = v ** 2 / (mp ** 2 / (n - 1) + ms ** 2 / (s - 1) + me ** 2 / ((n - 1) * (s - 1))) if v > 0 else 0
    df = min(max(df, min(n, s) - 1), n + s - 2)
    se = np.sqrt(max(v, mp, ms) / (n * s))
    p = 2 * st.t.sf(abs(mean) / se, df) if se > 0 else 1.0
    return float(mean), float(se), float(df), float(p)


def self_test() -> None:
    rng = np.random.default_rng(0)
    print("rejection rate at 0.05 without a true difference (sd of subject, run, residual):")
    for n in (14, 23):
        for sp, ss, se in ((.05, 0, .05), (.05, .02, .05), (.05, .05, .05), (.02, .05, .02)):
            p, q = [], []
            for _ in range(4000):
                d = rng.normal(0, sp, (n, 1)) + rng.normal(0, ss, (1, 5)) + rng.normal(0, se, (n, 5))
                p.append(crossed_test(d)[3])
                q.append(st.ttest_1samp(d.mean(1), 0).pvalue)
            print(f"  n={n} {sp} {ss} {se}: both random {np.mean(np.array(p) < .05):.3f}, "
                  f"subjects only {np.mean(np.array(q) < .05):.3f}")


def read(p: str) -> tuple[list, list]:
    """Per-person metrics of every run of one pipeline, after checking the runs."""
    rows, train = [], []
    truth = {}
    for ds, k in N_FOLDS.items():                   # LOSO runs of the main analysis
        for r in range(5):
            d = RESULTS_ROOT / ds / tag_for(p, r, "cuda")
            sub = pd.read_csv(d / "perfold.csv").drop_duplicates("fold").set_index("fold")
            for f in range(k):
                with np.load(d / "preds" / f"fold{f}.npz") as h:
                    z = {m: h[m] for m in ("y_te", *MODELS)}
                person = str(sub.test_subjects[f]).split(",")[0]
                truth.setdefault((ds, person), z["y_te"])
                assert np.array_equal(truth[ds, person], z["y_te"])
                for m in MODELS:
                    rows.append({"setting": f"{ds}_loso", "pipeline": p, "selection": -1,
                                 "seed_set": r, "person": person, "model": m,
                                 **measure(z["y_te"], z[m][:, 1])})

    def add(setting, p, sel, r, person, y, prob):
        ds = "chbmit" if setting == "reverse" else "siena"
        names = sorted(set(person))
        assert len(names) == N_FOLDS[ds]
        for s in names:
            q = person == s
            assert np.array_equal(y[q], truth[ds, s]), (setting, p, r, s)
            for m in MODELS:
                rows.append({"setting": setting, "pipeline": p, "selection": sel, "seed_set": r,
                             "person": s, "model": m, **measure(y[q], prob[m][q])})

    def new_run(setting, path, p, sel, r):
        with np.load(path / "fold0.npz") as h:
            z = {m: h[m] for m in h.files}
        i = json.loads((path / "fold0.json").read_text(encoding="utf-8"))
        assert i["device"] == "cuda" and i["epochs"] == 60 and (i["lr"], i["wd"]) == (1e-3, 1e-4)
        assert i["repeat"] == r and not set(z["idx_te"]) & set(z["idx_va"])
        src = "siena_" if setting == "reverse" else "chbmit_"
        assert all(s.startswith(src) for s in i["val_subjects"])
        w = i["models"]["score"]["blend_w"]
        assert np.abs(w * z["raw1d"] + (1 - w) * z["spec2d"] - z["score"]).max() < 1e-5
        person = np.array([g.split("_", 1)[1] for g in z["group_te"].astype(str)])
        add(setting, p, sel, r, person, z["y_te"], {m: z[m] for m in MODELS})
        for m in MODELS:
            train.append({"setting": setting, "pipeline": p, "selection": sel, "seed_set": r,
                          "model": m, "n_train_subjects": i["n_train_subjects"],
                          "n_validation_subjects": len(i["val_subjects"]),
                          "n_train_windows": i["n_train"], "n_validation_windows": i["n_val"],
                          "val_f1": i["models"][m]["val_f1"],
                          "best_epoch": i["models"][m].get("best_epoch")})

    for r in range(5):
        tag = f"chbmit_to_siena_{p}" + (f"_r{r}" if r else "") + "_cuda"
        d = RESULTS_ROOT / "cross" / tag
        with np.load(d / "preds.npz") as h:
            z = {m: h[m] for m in ("y_te", "subject", *MODELS)}
        add("forward", p, -1, r, z["subject"].astype(str), z["y_te"], {m: z[m][:, 1] for m in MODELS})
        i = json.loads((d / "meta.json").read_text(encoding="utf-8"))["train"]
        train.append({"setting": "forward", "pipeline": p, "selection": -1, "seed_set": r,
                      "model": "all", "n_train_windows": i["windows"],
                      "n_validation_windows": i["validation"]})
        new_run("reverse", REV / "reverse" / "siena_to_chbmit" / f"{p}_r{r}", p, -1, r)
    for s in range(3 if p == "P1" else 0):
        for r in range(5):
            new_run("reduced", REV / "reduced" / "chbmit14_to_siena" / f"sel{s}_r{r}", "P1", s, r)
    return rows, train


def tests(t: pd.DataFrame) -> pd.DataFrame:
    out = []
    for setting in ("forward", "reverse"):
        for p in PIPELINE_ORDER:
            for metric in ("f1_macro", "auprc"):
                x = t[(t.setting == setting) & (t.pipeline == p)].pivot(
                    index=["person"], columns=["model", "seed_set"], values=metric)
                block = []
                for a, b in combinations(FUSION, 2):
                    d = (x[a] - x[b]).to_numpy()
                    mean, se, df, pv = crossed_test(d)
                    block.append({"setting": setting, "pipeline": p, "metric": metric, "a": a, "b": b,
                                  "mean_diff": mean, "se": se, "df": df,
                                  "ci_half": st.t.ppf(.975, df) * se,
                                  "seed_sets_a_higher": int((d.mean(0) > 0).sum()), "p": pv,
                                  "p_subjects_only": st.ttest_1samp(d.mean(1), 0).pvalue})
                for q, h, g in zip(block, holm(np.array([q["p"] for q in block])),
                                   holm(np.array([q["p_subjects_only"] for q in block]))):
                    q["p_holm"], q["p_holm_subjects_only"] = float(h), float(g)
                out += block
    return pd.DataFrame(out)


def figure(run: pd.DataFrame, first: pd.DataFrame) -> None:
    from .make_figures import COLOR, MARKER, OPS, _plt
    from .make_revision_figures import legend, save
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(9.4, 2.9), constrained_layout=True,
                            gridspec_kw={"width_ratios": [1.5, 1.5, 1.1]})
    order = ["chbmit_loso", "reverse", "siena_loso", "forward"]
    lab = ["CHB-MIT\nto CHB-MIT", "Siena\nto CHB-MIT", "Siena\nto Siena", "CHB-MIT\nto Siena"]
    for j, s in enumerate(order):
        q = run[run.setting == s].groupby("model").f1_macro.agg(["mean", "std"])
        for k, m in enumerate(OPS):
            axs[0].errorbar(j + (k - 2) * .14, q.at[m, "mean"], yerr=q.at[m, "std"], fmt=MARKER[m],
                            color=COLOR[m], ms=4.5, elinewidth=1, mec="white", mew=.6)
            axs[1].bar(j + (k - 2) * .16, first.at[s, m], width=.145, color=COLOR[m])
    for ax, y, title in ((axs[0], "macro F1", "a  Macro F1"),
                         (axs[1], "runs ranked first (%)", "b  First place")):
        ax.set_xticks(range(4), lab, fontsize=7)
        ax.set_ylabel(y)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    q = run[(run.pipeline == "P1") & run.setting.isin(["forward", "reduced"])]
    for k, m in enumerate(OPS):
        a = q[(q.setting == "forward") & (q.model == m)].f1_macro.mean()
        b = q[(q.setting == "reduced") & (q.model == m)].groupby("selection").f1_macro.mean()
        x = (k - 2) * .05
        axs[2].plot([x, 1 + x], [a, b.mean()], color=COLOR[m], marker=MARKER[m], ms=5, lw=1.3,
                    mec="white", mew=.6)
        axs[2].plot([1.3 + x] * 3, b, ls="", marker=MARKER[m], ms=3.5, color=COLOR[m], alpha=.6, mew=0)
    axs[2].set_xticks([0, 1, 1.3], ["all\n23", "14\n(mean)", "14\n(each)"], fontsize=7)
    axs[2].set_xlabel("CHB-MIT subjects used")
    axs[2].set_ylabel("macro F1 on Siena")
    axs[2].set_title("c  Training size, P1", loc="left")
    axs[2].grid(axis="x", visible=False)
    legend(fig, OPS, 1.0)
    save(fig, "transfer")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    if ap.parse_args().self_test:
        return self_test()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        parts = list(pool.map(read, PIPELINE_ORDER))
    t, tr = (pd.DataFrame([x for q in parts for x in q[i]]) for i in (0, 1))
    t.to_csv(OUT / "perperson.csv", index=False, float_format="%.6f")
    tr.to_csv(OUT / "training.csv", index=False)
    key = ["setting", "pipeline", "selection", "seed_set", "model"]
    run = t.groupby(key)[list(METRICS)].mean().reset_index()
    g = run.groupby(["setting", "pipeline", "model"])[list(METRICS)].mean().reset_index()
    allp = run[run.setting != "reduced"].groupby(["setting", "model"])[list(METRICS)].mean().reset_index()
    summary = pd.concat([allp.assign(pipeline="all"), g])
    summary.to_csv(OUT / "summary.csv", index=False)
    pr = tests(t)
    pr.to_csv(OUT / "pairs.csv", index=False)

    op = run[run.model.isin(FUSION)]
    first, last = {}, {}
    for (metric, s), q in ((( m, s), op[op.setting == s]) for m in ("f1_macro", "auprc")
                           for s in ("chbmit_loso", "siena_loso", "forward", "reverse", "reduced")):
        w = q.pivot(index=["pipeline", "selection", "seed_set"], columns="model", values=metric)
        r = w.rank(axis=1, ascending=False)
        first[metric, s], last[metric, s] = 100 * (r == 1).mean(), 100 * (r == 5).mean()
    first = pd.DataFrame(first).T.rename_axis(["metric", "setting"])
    pd.concat({"first": first, "last": pd.DataFrame(last).T.rename_axis(["metric", "setting"])},
              names=["place"]).to_csv(OUT / "first.csv")

    tau = []
    for metric in ("f1_macro", "auprc"):
        v = g[g.model.isin(FUSION)].pivot(index=["setting", "pipeline"], columns="model", values=metric)
        for a, b in combinations(("chbmit_loso", "siena_loso", "forward", "reverse"), 2):
            for p in PIPELINE_ORDER:
                tau.append({"metric": metric, "a": a, "b": b, "pipeline": p,
                            "tau": st.kendalltau(v.loc[a, p], v.loc[b, p]).statistic})
    tau = pd.DataFrame(tau)
    tau.to_csv(OUT / "tau.csv", index=False)

    # Training size (P1): per Siena subject, all CHB-MIT subjects against 14 of them
    rd, q = [], t[(t.pipeline == "P1") & t.setting.isin(["forward", "reduced", "siena_loso"])]
    for metric in ("f1_macro", "auprc", "sensitivity", "specificity"):
        for m in MODELS:
            x = q[q.model == m].groupby(["setting", "person"])[metric].mean().unstack(0)
            d = x.reduced - x.forward
            sel = q[(q.model == m) & (q.setting == "reduced")].groupby("selection")[metric].mean()
            rd.append({"metric": metric, "model": m, "all_subjects": x.forward.mean(),
                       "subjects_14": x.reduced.mean(), "siena_loso": x.siena_loso.mean(),
                       "mean_diff": d.mean(), "ci_half": st.t.ppf(.975, 13) * d.sem(),
                       **{f"selection_{i}": sel[i] for i in range(3)}})
    rd = pd.DataFrame(rd)
    rd.to_csv(OUT / "reduced.csv", index=False)
    w = op[(op.pipeline == "P1") & op.setting.isin(["forward", "reduced"])].pivot(
        index=["setting", "selection", "seed_set"], columns="model", values="f1_macro")
    w.rank(axis=1, ascending=False).reset_index().to_csv(OUT / "reduced_ranks.csv", index=False)
    figure(run[run.model.isin(FUSION)], first.loc["f1_macro"])

    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 300)
    print(allp.round(3).to_string())
    print("\nfirst place, %\n", first.round(0).to_string())
    print("\nlast place, %\n", pd.DataFrame(last).T.round(0).to_string())
    print("\n", tau.groupby(["metric", "a", "b"]).tau.agg(["mean", "min", "max"]).round(2).to_string())
    print("\nsignificant pairs\n", pr.groupby(["setting", "metric"])[["p_holm", "p_holm_subjects_only"]]
          .agg([lambda x: (x < .05).sum(), "min"]).round(4).to_string())
    print(pr[pr.p_holm < .05].round(4).to_string(index=False))
    print("\n", rd.round(3).to_string(index=False))
    print(w.rank(axis=1, ascending=False).to_string())
    print(tr.groupby(["setting", "model"])[["n_train_subjects", "n_train_windows", "n_validation_windows", "val_f1", "best_epoch"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
