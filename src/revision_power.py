"""Minimum detectable effects, meaning of the equivalence margins, and sensitivity of the
inference to the dependence between LOSO folds (revision analyses; no training).

Everything uses the per-subject metrics of the submitted runs, averaged over the five
seed sets, so each subject enters once. Observed post hoc power is not computed: it is a
function of the p value and adds nothing to it.

Output (results_v2/revision/power/):
  mde.csv, mde_summary.csv         smallest difference detected with 80 percent power, and
                                   smallest margin shown equivalent with 80 percent power
                                   when the true difference is zero
  margin_events.csv, _summary.csv  macro F1 difference of every pair and run against its
                                   difference in missed seizures and false alarms per hour
  fold_correlation.csv             significant and equivalent pairs as the assumed fold
                                   correlation changes
  pooled_pairs.csv                 operator pairs with the nine pipelines averaged
  same_operator_null.csv           rejection rates between seed sets of one operator

Usage: python -m src.revision_power
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as st
from scipy.optimize import brentq

from .chbmit_stats import FUSION, ratios
from .config import RESULTS_ROOT
from .multiverse import PIPELINE_ORDER, discover_runs, load_long, to_array
from .stats import holm

OUT = RESULTS_ROOT / "revision" / "power"
METRICS = ("f1_macro", "auprc", "balanced_accuracy")
POWER = 0.8


def ncp_for_power(df: int, alpha: float, power: float = POWER) -> float:
    """Non-centrality at which a two-sided t test has the given power."""
    c = st.t.ppf(1 - alpha / 2, df)
    # the opposite tail is below 1e-4 at this power and is left out
    return brentq(lambda d: st.nct.sf(c, df, d) - power, 0.1, 10)


def tost_margin_se(df: int, alpha: float = 0.05, power: float = POWER) -> float:
    """Margin, in standard errors, shown equivalent with the given power at a true
    difference of zero (usual symmetric approximation for the two one-sided tests)."""
    return st.t.ppf(1 - alpha, df) + st.t.ppf((1 + power) / 2, df)


def corrected(d: np.ndarray, ratio: float) -> tuple[float, float, float, float]:
    """mean, standard error, p value, smallest equivalence margin at alpha 0.05."""
    k = len(d)
    se = np.sqrt((1 / k + ratio) * d.var(ddof=1))
    p = 2 * st.t.sf(abs(d.mean()) / se, k - 1)
    return d.mean(), se, p, abs(d.mean()) + st.t.ppf(0.95, k - 1) * se


def mde(arr: dict, ds: str, ratio: float) -> pd.DataFrame:
    rows = []
    for metric, y in arr.items():
        m = y.mean(axis=2)                                  # fold, pipeline, model
        k = len(m)
        n05, n005, eq = ncp_for_power(k - 1, .05), ncp_for_power(k - 1, .005), tost_margin_se(k - 1)
        for p, pipe in enumerate(PIPELINE_ORDER):
            for a, b in combinations(range(len(FUSION)), 2):
                d = m[:, p, a] - m[:, p, b]
                mean, se, pv, _ = corrected(d, ratio)
                rows.append({"dataset": ds, "metric": metric, "pipeline": pipe,
                             "a": FUSION[a], "b": FUSION[b], "n": k, "mean_diff": mean,
                             "sd": d.std(ddof=1), "se": se, "p": pv,
                             "mde_alpha05": n05 * se, "mde_alpha005": n005 * se,
                             "margin_80power": eq * se})
    return pd.DataFrame(rows)


def margin_events(ds: str, f1: np.ndarray, runs) -> pd.DataFrame:
    rows = []
    for r in runs:
        ev = pd.read_csv(r.path / "events" / "perperson.csv").groupby("model")[
            ["seizure_events", "detected", "false_alarms", "hours"]].sum()
        p = PIPELINE_ORDER.index(r.pipeline)
        for a, b in combinations(range(len(FUSION)), 2):
            d = f1[:, p, r.seed, a].mean() - f1[:, p, r.seed, b].mean()
            hi, lo = (FUSION[a], FUSION[b]) if d >= 0 else (FUSION[b], FUSION[a])
            H, L = ev.loc[hi], ev.loc[lo]
            rows.append({"dataset": ds, "pipeline": r.pipeline, "seed_set": r.seed,
                         "higher_f1": hi, "lower_f1": lo, "abs_diff_f1": abs(d),
                         "extra_missed_by_lower": H.detected - L.detected,
                         "diff_sensitivity": (H.detected - L.detected) / H.seizure_events,
                         "diff_fa_per_hour": (L.false_alarms - H.false_alarms) / H.hours})
    df = pd.DataFrame(rows)
    df["group"] = pd.cut(df.abs_diff_f1, [-1, .02, .05, 1], labels=["<=0.02", "0.02-0.05", ">0.05"])
    return df


def fold_correlation(f1: np.ndarray, ds: str) -> pd.DataFrame:
    m = f1.mean(axis=2)
    k = len(m)
    r_all, r_fit = ratios(k)
    grid = [("no correction", 0.0), ("held-out / all other subjects", r_all),
            ("held-out / fitted subjects", r_fit)]
    grid += [(f"rho = {r:g}", r / (1 - r)) for r in (.1, .15, .2, .3, .4, .5)]
    rows = []
    for name, ratio in grid:
        sig = eq5 = eq2 = 0
        for p in range(m.shape[1]):
            c = [corrected(m[:, p, a] - m[:, p, b], ratio)
                 for a, b in combinations(range(len(FUSION)), 2)]
            sig += int((holm(np.array([x[2] for x in c])) < .05).sum())
            eq5 += sum(x[3] <= .05 for x in c)
            eq2 += sum(x[3] <= .02 for x in c)
        rows.append({"dataset": ds, "assumption": name, "ratio": ratio,
                     "rho": ratio / (1 + ratio), "se_factor": np.sqrt(1 + k * ratio),
                     "significant_of_90": sig, "equivalent_0.05": eq5, "equivalent_0.02": eq2})
    return pd.DataFrame(rows)


def pooled(arr: dict, ds: str, ratio: float) -> pd.DataFrame:
    rows = []
    for metric, y in arr.items():
        m = y.mean(axis=(1, 2))
        part = []
        for a, b in combinations(range(len(FUSION)), 2):
            d = m[:, a] - m[:, b]
            mean, se, p, eq = corrected(d, ratio)
            part.append({"dataset": ds, "metric": metric, "a": FUSION[a], "b": FUSION[b],
                         "mean_diff": mean, "se": se, "p": p, "equiv_margin": eq,
                         "mde_alpha05": ncp_for_power(len(d) - 1, .05) * se})
        for row, q in zip(part, holm(np.array([x["p"] for x in part]))):
            rows.append(row | {"p_holm": q})
    return pd.DataFrame(rows)


def same_operator_null(arr: dict, ds: str, ratio: float) -> pd.DataFrame:
    rows = []
    for metric, y in arr.items():
        p0, p1 = [], []
        for p in range(y.shape[1]):
            for m in range(y.shape[3]):
                for s, t in combinations(range(y.shape[2]), 2):
                    d = y[:, p, s, m] - y[:, p, t, m]
                    p0.append(corrected(d, 0)[2])
                    p1.append(corrected(d, ratio)[2])
        rows.append({"dataset": ds, "metric": metric, "comparisons": len(p0),
                     "rejected_uncorrected": np.mean(np.array(p0) < .05),
                     "rejected_corrected": np.mean(np.array(p1) < .05)})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {k: [] for k in ("mde", "margin_events", "fold_correlation", "pooled_pairs",
                           "same_operator_null")}
    for ds in ("chbmit", "siena"):
        runs = [r for r in discover_runs(RESULTS_ROOT / ds, device="cuda")
                if r.pipeline in PIPELINE_ORDER]
        if len(runs) != 45:
            raise SystemExit(f"{ds}: {len(runs)} runs, 45 expected")
        long = load_long(runs)
        folds, seeds = sorted(long.fold.unique()), sorted(long.seed.unique())
        # to_array gives (fold, pipeline, model, seed); here (fold, pipeline, seed, model)
        arr = {m: to_array(long, m, FUSION, PIPELINE_ORDER, seeds, folds).swapaxes(2, 3)
               for m in METRICS}
        assert arr["f1_macro"].shape == (len(folds), 9, 5, 5) and np.isfinite(arr["f1_macro"]).all()
        ratio = ratios(len(folds))[0]
        res["mde"].append(mde(arr, ds, ratio))
        res["margin_events"].append(margin_events(ds, arr["f1_macro"], runs))
        res["fold_correlation"].append(fold_correlation(arr["f1_macro"], ds))
        res["pooled_pairs"].append(pooled(arr, ds, ratio))
        res["same_operator_null"].append(same_operator_null(arr, ds, ratio))
    res = {k: pd.concat(v, ignore_index=True) for k, v in res.items()}
    res["mde_summary"] = res["mde"].groupby(["dataset", "metric"])[
        ["mde_alpha05", "mde_alpha005", "margin_80power"]].describe(percentiles=[.25, .5, .75])
    res["mde_summary"].columns = ["_".join(c) for c in res["mde_summary"].columns]
    res["mde_summary"] = res["mde_summary"].filter(regex="min|25|50|75|max").reset_index()
    g = res["margin_events"].groupby(["dataset", "group"], observed=True)
    res["margin_events_summary"] = g.agg(
        comparisons=("abs_diff_f1", "size"),
        missed_median=("extra_missed_by_lower", "median"),
        missed_q10=("extra_missed_by_lower", lambda x: x.quantile(.1)),
        missed_q90=("extra_missed_by_lower", lambda x: x.quantile(.9)),
        abs_missed_median=("extra_missed_by_lower", lambda x: x.abs().median()),
        diff_sens_median=("diff_sensitivity", "median"),
        diff_fa_median=("diff_fa_per_hour", "median"),
        diff_fa_q10=("diff_fa_per_hour", lambda x: x.quantile(.1)),
        diff_fa_q90=("diff_fa_per_hour", lambda x: x.quantile(.9))).reset_index()
    for k, v in res.items():
        v.to_csv(OUT / f"{k}.csv", index=False)
    pd.set_option("display.width", 200, "display.max_columns", 40)
    for k in ("mde_summary", "margin_events_summary", "fold_correlation", "same_operator_null"):
        print(f"\n{k}\n" + res[k].round(4).to_string(index=False))
    pp = res["pooled_pairs"]
    print("\npooled_pairs\n" + pp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
