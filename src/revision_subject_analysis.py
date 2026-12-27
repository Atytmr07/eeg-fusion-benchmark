"""Exploratory: which held-out persons are hard, and does it go with their data?

Reads the subject characteristics (src/revision_patients.py) and the stored runs. A person's
performance is the mean of a fold metric over the five fusion operators, nine pipelines and
five seed sets, so that it describes the person and not one model. Macro F1 is the main
outcome; AUPRC is shown next to it.

Nine characteristics, chosen before the correlations were computed: three of the seizures
(number, rate per hour, median duration) and six of the recordings (signal quality outside
seizures). For each, within each dataset separately:

  rho        Spearman correlation over persons
  ci         95 percent bootstrap interval over persons (percentile, 10,000 resamples)
  p          two-sided permutation test (100,000 permutations); p_holm: Holm over the nine
             characteristics of one dataset and outcome
  loo        smallest and largest rho when one person is left out
  configs    rho computed separately for each of the 45 operator x pipeline combinations:
             the range, and the share with the same sign as rho

With 23 and 14 persons only strong correlations can be detected; the correlation that would
be found with 80 percent power (alpha = 0.05, no correction) is reported. Age is described
for Siena, where it is published, outside the family of nine. Seizure type is not
tested: 12 of the 14 Siena patients have the same type, and CHB-MIT publishes none.

Usage:  python -m src.revision_subject_analysis
Output: results_v2/revision/patients/ (subject_table_<dataset>.csv, correlations.csv,
        subject_analysis.png, subject_analysis.pdf)
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps

from .chbmit_stats import FUSION
from .config import RESULTS_ROOT
from .make_results import complete_runs
from .stats import holm

OUT = RESULTS_ROOT / "revision" / "patients"
NAMES = {"chbmit": "CHB-MIT", "siena": "Siena"}
FEATURES = {
    "n_seizures": "Number of seizures", "seizures_per_hour": "Seizures per hour",
    "seizure_median_s": "Median seizure duration", "amplitude_uv": "Signal amplitude",
    "flat_share": "Flat or dropout windows", "high_amp_share": "Windows above 500 µV",
    "line_db": "Mains noise", "hf_share": "Power above 30 Hz", "lf_ratio": "Power below 1 Hz"}
OUTCOMES = {"f1_macro": "macro F1", "auprc": "AUPRC"}
N_BOOT, N_PERM = 10_000, 100_000
INK, MUTED, GRID, BLUE = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6"


def ranks(x: np.ndarray) -> np.ndarray:
    """Ranks along the last axis, standardised, so that a product is a Spearman rho."""
    r = sps.rankdata(x, axis=-1)
    r = r - r.mean(-1, keepdims=True)
    s = np.sqrt((r ** 2).sum(-1, keepdims=True))
    return np.divide(r, s, out=np.full_like(r, np.nan), where=s > 0)


def rho(x: np.ndarray, y: np.ndarray) -> float:
    return float((ranks(x) * ranks(y)).sum(-1))


def correlate(x: np.ndarray, y: np.ndarray, rng) -> dict:
    n, r = len(x), rho(x, y)
    b = rng.integers(0, n, (N_BOOT, n))
    boot = (ranks(x[b]) * ranks(y[b])).sum(-1)
    perm = rng.permuted(np.tile(ranks(y), (N_PERM, 1)), axis=1) @ ranks(x)
    loo = [rho(np.delete(x, i), np.delete(y, i)) for i in range(n)]
    return {"n": n, "rho": r, "ci_low": np.nanpercentile(boot, 2.5),
            "ci_high": np.nanpercentile(boot, 97.5),
            "p": (1 + int((np.abs(perm) >= abs(r) - 1e-12).sum())) / (N_PERM + 1),
            "loo_min": min(loo), "loo_max": max(loo)}


def subject_table(ds: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per person, and the long table of their fold metrics."""
    inc, long, _ = complete_runs(RESULTS_ROOT / ds, ds, "cuda")
    if len(inc) != 45:
        raise SystemExit(f"{ds}: {len(inc)} complete runs, expected 45")
    long = long[long.model.isin(FUSION)]
    person = pd.read_csv(RESULTS_ROOT / ds / "loso_P0_cuda" / "events" / "perperson.csv")
    person = person.groupby("fold").person.first()
    long = long.assign(person=long.fold.map(person))
    t = pd.read_csv(OUT / f"{ds}_persons.csv").merge(
        pd.read_csv(OUT / f"{ds}_quality_persons.csv"), on="person", validate="one_to_one")
    g = long.groupby("person")
    for m in OUTCOMES:
        t[m] = t.person.map(g[m].mean())
        op = long.groupby(["person", "model"])[m].mean().unstack()
        t[f"{m}_operator_min"] = t.person.map(op.min(axis=1))
        t[f"{m}_operator_max"] = t.person.map(op.max(axis=1))
    for m in ("sensitivity", "specificity"):
        t[m] = t.person.map(g[m].mean())
    if t[list(FEATURES) + list(OUTCOMES)].isna().any().any() or len(t) != long.fold.nunique():
        raise SystemExit(f"{ds}: incomplete subject table")
    return t.sort_values("f1_macro").reset_index(drop=True), long


def analyse(ds: str, t: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    rng, rows = np.random.default_rng(20260727), []
    feats = dict(FEATURES) | ({"age_years": "Age"} if ds == "siena" else {})
    for m in OUTCOMES:
        cfg = long.groupby(["model", "pipeline", "person"])[m].mean().unstack()[t.person]
        block = []
        for f in feats:
            x = t[f].to_numpy(float)
            r = correlate(x, t[m].to_numpy(float), rng)
            c = np.array([rho(x, v) for v in cfg.to_numpy()])
            block.append({"dataset": ds, "outcome": m, "characteristic": f, **r,
                          "configs_min": c.min(), "configs_max": c.max(),
                          "configs_same_sign": (np.sign(c) == np.sign(r["rho"])).mean()})
        family = [b for b in block if b["characteristic"] in FEATURES]
        for b, h in zip(family, holm(np.array([b["p"] for b in family]))):
            b["p_holm"] = float(h)
        rows += block
    return pd.DataFrame(rows)


def detectable(n: int) -> float:
    """|rho| found with 80 percent power, two-sided alpha 0.05 (Fisher z approximation)."""
    return float(np.tanh((sps.norm.ppf(0.975) + sps.norm.ppf(0.8)) / np.sqrt(n - 3)))


def figure(tables: dict, cor: pd.DataFrame) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.edgecolor": GRID, "pdf.fonttype": 42})
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 7.4), height_ratios=[23, 13],
                           layout="constrained")
    for j, (ds, t) in enumerate(tables.items()):
        a, y = ax[0, j], np.arange(len(t))
        a.hlines(y, t.f1_macro_operator_min, t.f1_macro_operator_max, color=BLUE, alpha=.35,
                 lw=2)
        a.plot(t.f1_macro, y, "o", ms=6, color=BLUE, mec="white", mew=.8)
        a.set_yticks(y, t.person)
        a.set_xlim(.35, 1)
        a.set_xlabel("Macro F1 (mean, and range of the operators)")
        a.set_title(f"{'ab'[j]}  {NAMES[ds]}, {len(t)} persons", loc="left", weight="bold",
                    fontsize=9)
        b = ax[1, j]
        c = cor[(cor.dataset == ds) & (cor.outcome == "f1_macro")
                & cor.characteristic.isin(FEATURES)].iloc[::-1]
        y = np.arange(len(c))
        b.axvline(0, color=MUTED, lw=.8)
        b.hlines(y, c.ci_low, c.ci_high, color=BLUE, alpha=.35, lw=2)
        b.plot(c.rho, y, "o", ms=6, color=BLUE, mec="white", mew=.8)
        b.set_yticks(y, [FEATURES[f] for f in c.characteristic] if j == 0 else [])
        b.set_xlim(-1, 1)
        b.set_xlabel("Spearman correlation with macro F1 (95% CI)")
        b.set_title(f"{'cd'[j]}  {NAMES[ds]}", loc="left", weight="bold", fontsize=9)
    for a in ax.flat:
        a.spines[["top", "right", "left"]].set_visible(False)
        a.grid(axis="x", color=GRID, lw=.6)
        a.set_axisbelow(True)
        a.tick_params(length=0)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"subject_analysis.{ext}", dpi=300)


def main() -> None:
    tables, cors = {}, []
    for ds in NAMES:
        t, long = subject_table(ds)
        t.round(5).to_csv(OUT / f"subject_table_{ds}.csv", index=False)
        tables[ds] = t
        cors.append(analyse(ds, t, long))
        print(f"\n{NAMES[ds]}: detectable |rho| with 80% power: {detectable(len(t)):.2f}")
        print(t[["person", "f1_macro", "auprc", "sensitivity", "specificity",
                 *FEATURES]].round(3).to_string(index=False))
    cor = pd.concat(cors)
    cor.round(5).to_csv(OUT / "correlations.csv", index=False)
    print(cor.round(3).to_string(index=False))
    figure(tables, cor)


if __name__ == "__main__":
    main()
