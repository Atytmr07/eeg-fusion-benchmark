"""Figures of the revision analyses on complete recordings, from stored tables.

  full_recordings   macro F1 and AUPRC sampled, prevalence-adjusted and on complete
                    recordings (src/revision_full.py), CHB-MIT and Siena
  alarms            CHB-MIT: sensitivity against false alarms per hour over the threshold
                    grid, without a rule and with two consecutive windows; the operating
                    points reached with validation-chosen thresholds; detection latency
                    (src/revision_alarms.py)

Usage:  python -m src.make_revision_figures [--pipeline P1]
Output: results_v2/revision/figures/<name>_<pipeline>.png, .pdf
"""
from __future__ import annotations

import argparse

import pandas as pd

from .config import RESULTS_ROOT
from .make_figures import COLOR, GRID, INK2, MARKER, NAMES, OPS, _plt

REV = RESULTS_ROOT / "revision"
OUT = REV / "figures"
SHALLOW = ("#8a867b", "X")
SETTINGS = ["sampled", "adjusted", "full"]


def style(m):
    c, k = SHALLOW if m == "shallow" else (COLOR[m], MARKER[m])
    return {"color": c, "marker": k, "ms": 5, "lw": 1.3, "mec": "white", "mew": .6}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    print("saved", OUT / f"{name}.png")


def legend(fig, models, y):
    from matplotlib.lines import Line2D
    names = {"shallow": "logistic regression"}
    fig.legend([Line2D([], [], **style(m)) for m in models], [names.get(m, m) for m in models],
               loc="lower center", bbox_to_anchor=(.5, y), ncol=len(models), frameon=False)


def full_recordings(pipe: str) -> None:
    plt = _plt()
    fig, axs = plt.subplots(1, 4, figsize=(9.4, 2.7), constrained_layout=True)
    models = [*OPS, "shallow"]
    for i, ds in enumerate(("chbmit", "siena")):
        s = pd.read_csv(REV / "full" / f"{ds}_{pipe}" / "summary.csv")
        pp = pd.read_csv(REV / "full" / f"{ds}_{pipe}" / "perperson.csv")
        q = pp[(pp.setting == "full") & (pp.model == "late") & (pp.seed_set == 0)]
        prev = q.n_ictal / q.n
        for j, (metric, label) in enumerate((("f1_macro", "macro F1"), ("auprc", "AUPRC"))):
            ax = axs[2 * i + j]
            v = s[s.metric == metric].pivot(index="setting", columns="model", values="mean")
            # no alarm at all: F1 of the ictal class 0; AUPRC of a random ranking: prevalence
            ref = ((1 - prev) / (2 - prev)).mean() if j == 0 else prev.mean()
            ax.plot([.8, 2.2], [ref, ref], color=INK2, lw=1, ls=(0, (4, 3)))
            ax.text(.75, ref - .012 if j == 0 else ref + .03, "no alarms" if j == 0 else "chance",
                    color=INK2, fontsize=7, ha="right", va="center")
            for m in models:
                ax.plot(range(3), v.loc[SETTINGS, m], clip_on=False, **style(m))
            ax.set_xticks(range(3), ["sampled", "adjusted", "complete"], fontsize=7)
            ax.set_xlim(-.2, 2.25)
            ax.set_ylim(*((.4, .8) if j == 0 else (0, .8)))
            ax.set_ylabel(label)
            ax.set_title(f"{'abcd'[2 * i + j]}  {NAMES[ds]}", loc="left")
            ax.grid(axis="x", visible=False)
    legend(fig, models, 1.0)
    save(fig, f"full_recordings_{pipe}")


def alarms(pipe: str) -> None:
    plt = _plt()
    d = REV / "alarms" / f"chbmit_{pipe}"
    froc, tg = pd.read_csv(d / "froc.csv"), pd.read_csv(d / "targets.csv")
    fig, axs = plt.subplots(1, 4, figsize=(9.4, 2.8), constrained_layout=True)
    for ax, rule, title in ((axs[0], "none", "a  No rule"),
                            (axs[1], "2cons", "b  Two consecutive")):
        for m in OPS:
            b = froc[(froc.rule == rule) & (froc.model == m)].sort_values("threshold")
            st = style(m)
            ax.plot(b.fa_per_hour, b.sensitivity, color=st["color"], lw=1.3)
            p = b[b.threshold == .5]
            ax.plot(p.fa_per_hour, p.sensitivity, ls="", **{k: st[k] for k in st if k != "lw"})
        ax.set_xscale("log")
        ax.set_xlim(.1, 30)
        ax.set_xticks([.1, 1, 10], ["0.1", "1", "10"])
        ax.set_ylim(0, 1)
        ax.set_title(title, loc="left")
        ax.set_xlabel("false alarms per hour")
    axs[0].set_ylabel("seizure-level sensitivity")
    t = tg[tg.rule == "2cons"].set_index(["target", "model"])
    ax = axs[2]
    for m in OPS:
        x = [t.loc[(g, m), "fa_per_hour_pooled"] for g in (.5, 1.)]
        y = [t.loc[(g, m), "sensitivity_pooled"] for g in (.5, 1.)]
        st = style(m)
        ax.plot(x, y, color=st["color"], lw=1)
        ax.plot(x[0], y[0], ls="", marker=st["marker"], ms=5, mfc="white", mec=st["color"])
        ax.plot(x[1], y[1], ls="", marker=st["marker"], ms=5, color=st["color"])
    for g in (.5, 1.):
        ax.axvline(g, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set_xlim(.3, 1.08)
    ax.set_ylim(.15, .4)
    ax.set_title("c  Validation thresholds", loc="left")
    ax.set_xlabel("false alarms per hour")
    ax.text(.52, .385, "target 0.5\n(open)", fontsize=7, color=INK2, va="top")
    ax.text(.98, .385, "target 1\n(filled)", fontsize=7, color=INK2, va="top", ha="right")
    ax = axs[3]
    for i, m in enumerate(OPS):
        for dx, rule in ((-.17, "none"), (.17, "2cons")):
            r = tg[(tg.rule == rule) & (tg.target == 1) & (tg.model == m)].iloc[0]
            c = COLOR[m]
            ax.plot([i + dx] * 2, [r.latency_q25_s, r.latency_q75_s], color=c, lw=1.6)
            ax.plot(i + dx, r.latency_median_s, marker=MARKER[m], ms=5, ls="", mec=c,
                    mfc="white" if rule == "none" else c)
    ax.set_xticks(range(len(OPS)), OPS, rotation=40, ha="right")
    ax.set_ylim(0, 60)
    ax.set_ylabel("latency (s)")
    ax.set_title("d  Latency, target 1", loc="left")
    ax.text(.03, .97, "open: no rule   filled: two consecutive", transform=ax.transAxes, fontsize=6.5,
            color=INK2, va="top")
    ax.grid(axis="x", visible=False)
    legend(fig, OPS, 1.0)
    save(fig, f"alarms_{pipe}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="P1", choices=["P0", "P1"])
    a = ap.parse_args()
    full_recordings(a.pipeline)
    alarms(a.pipeline)
