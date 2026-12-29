"""Score fusion at the parameter budget of the jointly trained operators (P1, LOSO, five
seed sets). Compares the runs of src/revision_train.py --exp matched with the submitted
ones; no training.

The two branches of the matched version are widened to 102,859 parameters together, against
63,396 in the submitted version and 102,547 to 102,921 for the joint operators. Corpus,
splits, validation subjects, seeds and training settings are the submitted ones.

Metrics are averaged over seed sets within each held-out person, then compared with the
corrected paired t test of the main analysis. Holm correction: over the ten operator pairs
of a dataset and metric, once with the submitted and once with the matched score fusion;
over the six branch comparisons. The direct comparison matched - submitted is one planned
test per dataset and metric.

Output (results_v2/revision/matched/): perfold.csv, summary.csv, operator_pairs.csv,
matched_vs_submitted.csv, branches.csv, by_seed.csv, ranks.csv, training.csv
and results_v2/revision/figures/matched_P1.png, .pdf

Usage: python -m src.revision_matched
"""
from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.metrics import average_precision_score

from .chbmit_stats import FUSION, ratios
from .config import RESULTS_ROOT
from .evaluate import metrics
from .revision_power import corrected, ncp_for_power
from .stats import holm

OUT = RESULTS_ROOT / "revision" / "matched"
METRICS = ("f1_macro", "auprc", "balanced_accuracy", "sensitivity", "specificity", "auc")
TESTED = METRICS[:3]
JOINT = FUSION[:4]
OLD = ("raw1d", "spec2d", "raw1d_wide", "spec2d_wide", *FUSION)
NEW = {"raw1d_matched": "raw1d_matched", "spec2d_matched": "spec2d_matched",
       "score": "score_matched"}
N_FOLDS = {"chbmit": 23, "siena": 14}


def measure(y: np.ndarray, p: np.ndarray) -> dict:
    m = metrics(y, p, 2)
    return {"f1_macro": m["f1_macro"], "auprc": average_precision_score(y, p[:, 1]),
            "balanced_accuracy": m["recall_macro"], "sensitivity": m["recall_c1"],
            "specificity": m["recall_c0"], "auc": m["auc"]}


def read(ds: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-fold metrics of both versions, after checking that they are comparable."""
    rows, train = [], []
    for r in range(5):
        old_dir = RESULTS_ROOT / ds / ("loso_P1_cuda" if r == 0 else f"loso_P1_r{r}_cuda")
        ref = pd.read_csv(old_dir / "perfold.csv").set_index(["fold", "model"])
        for k in range(N_FOLDS[ds]):
            old = np.load(old_dir / "preds" / f"fold{k}.npz")
            new = np.load(OUT / ds / f"P1_r{r}" / f"fold{k}.npz")
            info = json.loads((OUT / ds / f"P1_r{r}" / f"fold{k}.json").read_text(encoding="utf-8"))
            y = old["y_te"]
            assert np.array_equal(old["idx_te"], new["idx_te"]) and np.array_equal(y, new["y_te"])
            assert not set(new["idx_te"]) & set(new["idx_va"])
            assert info["device"] == "cuda" and info["repeat"] == r and info["epochs"] == 60
            assert (info["lr"], info["wd"]) == (1e-3, 1e-4)
            two = lambda p: np.stack([1 - p, p], axis=1)
            w = info["models"]["score"]["blend_w"]
            mix = w * new["raw1d_matched"] + (1 - w) * new["spec2d_matched"]
            assert np.abs(mix - new["score"]).max() < 1e-5
            key = {"dataset": ds, "seed_set": r, "fold": k, "person": ref.loc[(k, "score"), "test_subjects"]}
            for m in OLD:
                v = measure(y, old[m])
                assert abs(v["f1_macro"] - ref.loc[(k, m), "f1_macro"]) < 1e-9
                rows.append(key | {"model": m} | v)
            for m, name in NEW.items():
                rows.append(key | {"model": name} | measure(y, two(new[m])))
            for m, name in NEW.items():
                i = info["models"][m]
                train.append(key | {"model": name, "params": i["params"], "sec": i["sec"],
                                    "best_epoch": i.get("best_epoch"), "val_f1": i["val_f1"],
                                    "blend_w": i.get("blend_w")})
            for m in FUSION:
                i = ref.loc[(k, m)]
                train.append(key | {"model": m, "params": i.params, "sec": i.sec,
                                    "best_epoch": i.best_epoch, "val_f1": i.val_f1,
                                    "blend_w": i.blend_w})
    return pd.DataFrame(rows), pd.DataFrame(train)


def compare(t: pd.DataFrame, ds: str, metric: str, pairs) -> pd.DataFrame:
    """Corrected paired tests on the per-person means; Holm over the given pairs."""
    x = t[t.dataset == ds].groupby(["fold", "model"])[metric].mean().unstack()
    ratio = ratios(len(x))[0]
    rows = []
    for a, b in pairs:
        d = (x[a] - x[b]).to_numpy()
        mean, se, p, margin = corrected(d, ratio)
        rows.append({"dataset": ds, "metric": metric, "a": a, "b": b, "n": len(d),
                     "mean_a": x[a].mean(), "mean_b": x[b].mean(), "mean_diff": mean, "se": se,
                     "persons_a_higher": int((d > 0).sum()), "persons_b_higher": int((d < 0).sum()),
                     "p": p, "equiv_margin": margin,
                     "mde_80power": ncp_for_power(len(d) - 1, .05) * se})
    out = pd.DataFrame(rows)
    out["ci_half"] = st.t.ppf(.975, out.n - 1) * out.se
    out["p_holm"] = holm(out.p.to_numpy())
    return out


def figure(t: pd.DataFrame) -> None:
    from .make_figures import COLOR, INK2, MARKER, _plt
    from .make_revision_figures import save
    plt = _plt()
    fig, axs = plt.subplots(1, 4, figsize=(9.4, 2.9), constrained_layout=True,
                            gridspec_kw={"width_ratios": [1.5, 1, 1.5, 1]})
    order = [*JOINT, "score", "score_matched"]
    label = [*JOINT, "score (submitted)", "score (matched)"]
    for i, ds in enumerate(("chbmit", "siena")):
        q = t[t.dataset == ds]
        ax = axs[2 * i]
        s = q.groupby(["model", "seed_set"]).f1_macro.mean()
        for j, m in enumerate(order):
            op = "score" if m == "score_matched" else m
            v = s[m].to_numpy()
            ax.scatter(j + np.linspace(-.2, .2, 5), v, s=16, color=COLOR[op], marker=MARKER[op],
                       alpha=.55, lw=0)
            ax.plot([j - .32, j + .32], [v.mean()] * 2, color=COLOR[op], lw=2,
                    ls="--" if m == "score_matched" else "-")
        ax.set_xticks(range(len(order)), label, rotation=45, ha="right")
        ax.set_ylabel("macro F1")
        ax.set_title({"chbmit": "CHB-MIT", "siena": "Siena"}[ds] + ", five seed sets")
        ax = axs[2 * i + 1]
        x = q.groupby(["fold", "model"]).f1_macro.mean().unstack()
        ax.scatter(x.score, x.score_matched, s=16, color=COLOR["score"], lw=0)
        lim = [min(x.score.min(), x.score_matched.min()) - .03, max(x.score.max(), x.score_matched.max()) + .03]
        ax.plot(lim, lim, color=INK2, lw=.8, ls=":")
        ax.set(xlim=lim, ylim=lim, xlabel="submitted, macro F1", ylabel="matched, macro F1")
        ax.set_aspect("equal")
        ax.set_title("held-out persons")
    save(fig, "matched_P1")


def main() -> None:
    parts = [read(ds) for ds in N_FOLDS]
    t, tr = (pd.concat([p[i] for p in parts], ignore_index=True) for i in (0, 1))
    person = t.groupby(["dataset", "model", "fold"])[list(METRICS)].mean()
    g = person.groupby(["dataset", "model"])
    summary = pd.concat({"mean": g.mean(), "sd": g.std(ddof=1)}, axis=1)
    summary.columns = [f"{m}_{s}" for s, m in summary.columns]
    with_old = list(combinations(FUSION, 2))
    with_new = list(combinations((*JOINT, "score_matched"), 2))
    branch = [("raw1d_matched", "raw1d"), ("spec2d_matched", "spec2d"),
              ("score_matched", "raw1d_matched"), ("score_matched", "spec2d_matched"),
              ("score", "raw1d"), ("score", "spec2d")]
    ops, direct, br = [], [], []
    for ds in N_FOLDS:
        for m in TESTED:
            ops += [compare(t, ds, m, with_old).assign(score_version="submitted"),
                    compare(t, ds, m, with_new).assign(score_version="matched")]
            direct.append(compare(t, ds, m, [("score_matched", "score")]))
            br.append(compare(t, ds, m, branch))
    ops, direct, br = (pd.concat(x, ignore_index=True) for x in (ops, direct, br))
    direct = direct.drop(columns="p_holm")
    s = t.groupby(["dataset", "seed_set", "model"])[list(TESTED)].mean().reset_index()
    rank = []
    for v, models in (("submitted", FUSION), ("matched", (*JOINT, "score_matched"))):
        for m in TESTED:
            x = s[s.model.isin(models)].pivot(index=["dataset", "seed_set"], columns="model", values=m)
            r = x.rank(axis=1, ascending=False).stack().rename("rank").reset_index()
            rank.append(r.assign(metric=m, score_version=v))
    rank = pd.concat(rank, ignore_index=True)
    for name, d in (("perfold", t), ("summary", summary.reset_index()), ("operator_pairs", ops),
                    ("matched_vs_submitted", direct), ("branches", br), ("by_seed", s),
                    ("ranks", rank), ("training", tr)):
        d.to_csv(OUT / f"{name}.csv", index=False)
    figure(t)
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200)
    print(summary.round(3).to_string())
    print("\nmatched - submitted\n" + direct.round(4).to_string(index=False))
    print("\npairs with score fusion\n" + ops[(ops.b.str.startswith("score"))].drop(columns=["n", "mean_a", "mean_b"]).round(4).to_string(index=False))
    print("\nsignificant operator pairs\n" + ops[ops.p_holm < .05].round(4).to_string(index=False))
    print("\nbranches\n" + br.drop(columns=["n"]).round(4).to_string(index=False))
    q = rank[rank.model.str.startswith("score")]
    print("\nrank of score fusion by seed set\n" + q.pivot(index=["dataset", "metric", "seed_set"], columns="score_version", values="rank").to_string())
    print("\ntraining\n" + tr.groupby(["dataset", "model"])[["params", "best_epoch", "val_f1", "blend_w"]].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
