"""What the equivalence margins mean, and how they compare with the smallest detectable
differences. Uses the tables of src/revision_power.py and the submitted runs; no training.

  mde_vs_margin.csv    pairs whose minimum detectable difference, or smallest margin shown
                       equivalent with 80 percent power, is within a given margin
  equivalence.csv      pairs shown equivalent within 0.02, 0.05 and 0.10 (corrected test)
  seed_reference.csv   differences between two seed sets of one operator: macro F1, missed
                       seizures, false alarms per hour. The scale on which differences between
                       operators have to be read
  events_groups.csv    the same quantities for operator pairs, by size of the difference
  events_relation.csv  rank correlation of macro F1 differences with event differences
  window_tradeoff.csv  change in window sensitivity or specificity alone that moves macro F1
                       by 0.02 and 0.05 at the mean operating point of the submitted runs

Siena recordings are cut around seizures. Its false alarms per hour are listed for
completeness only and do not represent clinical use (docs/EVENTS.md).

Output: results_v2/revision/power/ and results_v2/revision/figures/margins.png, .pdf
Usage: python -m src.revision_margins      (after python -m src.revision_power)
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as st
from scipy.optimize import brentq

from .chbmit_stats import FUSION, ratios
from .config import RESULTS_ROOT
from .multiverse import PIPELINE_ORDER, discover_runs
from .revision_power import METRICS, OUT, corrected

GROUPS = ["<=0.02", "0.02-0.05", ">0.05"]
MARGINS = (.02, .05, .10)
TITLE = {"chbmit": "CHB-MIT", "siena": "Siena"}


def group(x: pd.Series) -> pd.Series:
    return pd.cut(x, [-1, .02, .05, 1], labels=GROUPS)


def seed_reference(ds: str) -> tuple[pd.DataFrame, tuple[float, float]]:
    """Differences between seed sets of one operator and pipeline; mean window operating point."""
    rows, window = {}, []
    for r in discover_runs(RESULTS_ROOT / ds, device="cuda"):
        if r.pipeline not in PIPELINE_ORDER:
            continue
        f = pd.read_csv(r.path / "perfold.csv")
        f = f[f.model.isin(FUSION)]
        window.append((f.recall_c1.mean(), f.recall_c0.mean()))
        e = pd.read_csv(r.path / "events" / "perperson.csv").groupby("model")[
            ["seizure_events", "detected", "false_alarms", "hours"]].sum()
        for m in FUSION:
            rows[r.pipeline, m, r.seed] = (f.loc[f.model == m, "f1_macro"].mean(), e.detected[m],
                                           e.false_alarms[m] / e.hours[m], e.seizure_events[m])
    out = []
    for p in PIPELINE_ORDER:
        for m in FUSION:
            for s, t in combinations(range(5), 2):
                a, b = rows[p, m, s], rows[p, m, t]
                out.append({"dataset": ds, "pipeline": p, "model": m, "seed_a": s, "seed_b": t,
                            "abs_diff_f1": abs(a[0] - b[0]), "abs_missed": abs(a[1] - b[1]),
                            "abs_fa_per_hour": abs(a[2] - b[2]), "seizures": a[3]})
    assert len(out) == 450 and len(window) == 45
    return pd.DataFrame(out), tuple(np.mean(window, axis=0))


def macro_f1(sens: float, spec: float, prev: float = .2) -> float:
    tp, fn = prev * sens, prev * (1 - sens)
    tn, fp = (1 - prev) * spec, (1 - prev) * (1 - spec)
    return .5 * (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn))


def tradeoff(ds: str, sens: float, spec: float) -> list:
    """Pooled windows at 20 percent prevalence: a translation, not a per-person mean."""
    base, rows = macro_f1(sens, spec), []
    for d in MARGINS[:2]:
        lower_sens = sens - brentq(lambda x: macro_f1(x, spec) - base + d, 0, sens)
        lower_spec = spec - brentq(lambda x: macro_f1(sens, x) - base + d, .3, spec)
        rows.append({"dataset": ds, "sensitivity": sens, "specificity": spec, "macro_f1": base, "drop": d,
                     "sensitivity_change": lower_sens, "specificity_change": lower_spec,
                     "false_windows_per_hour": 360 * lower_spec})
    return rows


def figure(mde: pd.DataFrame, ev: pd.DataFrame, ref: pd.DataFrame) -> None:
    from .make_figures import COLOR, INK2, _plt
    from .make_revision_figures import save
    plt = _plt()
    blue, orange = COLOR["early"], COLOR["late"]
    fig = plt.figure(figsize=(9.4, 6.6), constrained_layout=True)
    top, low = fig.subfigures(2, 1, height_ratios=[1.12, 1])
    axs = top.subplots(1, 2, sharey=True, sharex=True)
    pairs = list(combinations(FUSION, 2))
    for ax, ds in zip(axs, TITLE):
        q = mde[(mde.dataset == ds) & (mde.metric == "f1_macro")]
        for i, (a, b) in enumerate(pairs):
            v = q[(q.a == a) & (q.b == b)]
            y = len(pairs) - 1 - i
            ax.scatter(v.mde_alpha05, np.full(len(v), y), s=17, color=blue, alpha=.65, lw=0,
                       label="one pipeline" if i == 0 else None)
            ax.plot([v.mde_alpha05.median()] * 2, [y - .3, y + .3], color=INK2, lw=1.8,
                    label="median" if i == 0 else None)
        for d in MARGINS[:2]:
            ax.axvline(d, color=orange, lw=1, ls="--", label="margins 0.02 and 0.05" if d == .02 else None)
        ax.set_yticks(range(len(pairs)), [f"{a} \u2212 {b}" for a, b in pairs][::-1])
        ax.set_xlim(0, 1.04 * mde[mde.metric == "f1_macro"].mde_alpha05.max())   # shared axis
        ax.set_xlabel("minimum detectable macro F1 difference")
        ax.set_title(f"{TITLE[ds]}, n = {q.n.iloc[0]}")
    h, l = axs[0].get_legend_handles_labels()
    top.legend(h, l, loc="outside upper center", ncol=3, frameon=False)
    axs = low.subplots(1, 3)
    for ax, (ds, c, label) in zip(axs, (("chbmit", "extra_missed_by_lower", "additional missed seizures"),
                                        ("chbmit", "diff_fa_per_hour", "additional false alarms per hour"),
                                        ("siena", "extra_missed_by_lower", "additional missed seizures"))):
        q = ev[ev.dataset == ds]
        ax.scatter(q.abs_diff_f1, q[c], s=9, color=blue, alpha=.4, lw=0)
        ax.axhline(0, color=INK2, lw=.8)
        for d in MARGINS[:2]:
            ax.axvline(d, color=orange, lw=1, ls="--")
        ax.set_xlim(0)
        ax.set_xlabel("macro F1 difference")
        ax.set_ylabel(label)
        n = ref[ref.dataset == ds].seizures.iloc[0]
        ax.set_title(TITLE[ds] + (f", {n:.0f} seizures" if "missed" in c else ""))
    save(fig, "margins")


def main() -> None:
    mde, ev = pd.read_csv(OUT / "mde.csv"), pd.read_csv(OUT / "margin_events.csv")
    ev["group"] = group(ev.abs_diff_f1)
    ref, trade = [], []
    for ds in TITLE:
        r, op = seed_reference(ds)
        ref.append(r)
        trade += tradeoff(ds, *op)
    ref = pd.concat(ref, ignore_index=True)
    cmp_, eq = [], []
    for (ds, m), q in mde.groupby(["dataset", "metric"]):
        n = q.n.iloc[0]
        smallest = q.mean_diff.abs() + st.t.ppf(.95, n - 1) * q.se
        for d in MARGINS:
            cmp_.append({"dataset": ds, "metric": m, "margin": d, "pairs": len(q)}
                        | {k: int((q[k] <= d).sum()) for k in ("mde_alpha05", "mde_alpha005", "margin_80power")})
            eq.append({"dataset": ds, "metric": m, "margin": d, "pairs": len(q),
                       "equivalent": int((smallest <= d).sum())})
    eq = pd.DataFrame(eq)
    known = pd.read_csv(OUT / "fold_correlation.csv").query("assumption == 'held-out / all other subjects'").set_index("dataset")
    for ds in TITLE:                                       # agrees with the earlier table
        q = eq[(eq.dataset == ds) & (eq.metric == "f1_macro")].set_index("margin").equivalent
        assert (q[.05], q[.02]) == (known.loc[ds, "equivalent_0.05"], known.loc[ds, "equivalent_0.02"])
    ev["abs_missed"], ev["abs_fa"] = ev.extra_missed_by_lower.abs(), ev.diff_fa_per_hour.abs()
    ev["both_worse"] = (ev.extra_missed_by_lower > 0) & (ev.diff_fa_per_hour > 0)
    ev["opposed"] = ev.extra_missed_by_lower * ev.diff_fa_per_hour < 0
    q10, q90 = (lambda x: x.quantile(.1)), (lambda x: x.quantile(.9))
    groups = ev.groupby(["dataset", "group"], observed=True).agg(
        comparisons=("abs_missed", "size"), missed_median=("extra_missed_by_lower", "median"),
        missed_q10=("extra_missed_by_lower", q10), missed_q90=("extra_missed_by_lower", q90),
        abs_missed_median=("abs_missed", "median"), sens_median=("diff_sensitivity", "median"),
        sens_q10=("diff_sensitivity", q10), sens_q90=("diff_sensitivity", q90),
        fa_median=("diff_fa_per_hour", "median"), fa_q10=("diff_fa_per_hour", q10),
        fa_q90=("diff_fa_per_hour", q90), abs_fa_median=("abs_fa", "median"),
        both_worse=("both_worse", "mean"), opposed=("opposed", "mean")).reset_index()
    rel = pd.DataFrame([{"dataset": ds, "event_metric": c, "spearman": st.spearmanr(q.abs_diff_f1, q[c]).statistic}
                        for ds, q in ev.groupby("dataset")
                        for c in ("extra_missed_by_lower", "diff_fa_per_hour", "abs_missed", "abs_fa")])
    cmp_, trade = pd.DataFrame(cmp_), pd.DataFrame(trade)
    for name, d in (("mde_vs_margin", cmp_), ("equivalence", eq), ("seed_reference", ref),
                    ("events_groups", groups), ("events_relation", rel), ("window_tradeoff", trade)):
        d.to_csv(OUT / f"{name}.csv", index=False)
    figure(mde, ev, ref)
    pd.set_option("display.width", 220, "display.max_columns", 40)
    for name, d in (("mde vs margin", cmp_), ("equivalence", eq), ("groups", groups), ("relation", rel), ("trade-off", trade)):
        print(f"\n{name}\n" + d.round(3).to_string(index=False))
    print("\nseed sets of one operator\n" + ref.groupby("dataset")[["abs_diff_f1", "abs_missed", "abs_fa_per_hour", "seizures"]]
          .describe(percentiles=[.5, .9]).T.round(3).to_string())
    print(ref.groupby("dataset").abs_diff_f1.agg(within_002=lambda x: (x <= .02).mean(), within_005=lambda x: (x <= .05).mean()).round(3))
    a = ev.groupby("dataset")[["abs_diff_f1", "abs_missed", "abs_fa"]].median()
    print("\noperator pairs, same quantities, medians\n" + a.round(3).to_string())


if __name__ == "__main__":
    main()
