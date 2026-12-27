"""Training runs of the revision, one driver for all experiments.

Experiments (--exp), each with the training settings of src/chbmit_run.py unless stated:
  check       retrain fold 0 of a submitted run; its predictions must match the saved ones.
              Run this first on a machine: it shows that new runs can be compared with the
              submitted ones.
  reverse     train once on all Siena subjects, test on every CHB-MIT subject
              (nine pipelines, five seed sets); validation subjects from Siena only
  reduced     train on 14 randomly chosen CHB-MIT subjects, test on Siena
              (P1, three selections, five seed sets)
  matched     score fusion with its two branches widened to the joint models' total
              (P1, LOSO, five seed sets)
  hpo         twelve learning rate x weight decay settings for every operator (P1, LOSO).
              Search with seed set 0; the setting with the best validation macro F1 is then
              trained with seed sets 1 and 2. The test subject plays no part in the choice.
  sampling    B other validation subjects, C other non-ictal windows, D both (P1, LOSO,
              three selections, seed set 0). A is the submitted run. Test predictions are
              stored for the original test windows and for the redrawn ones.
  factorial   the four cells of band-pass x normalisation x GEDAI missing from the nine
              pipelines (CHB-MIT, seed sets 0 to 2)
  jackknife   LOSO repeated without each subject in turn (P1, seed set 0)

Output: results_v2/revision/<exp>/<dataset>/<condition>/fold<k>.npz with test and
validation probabilities of every model, labels and corpus indices, and fold<k>.json with
training details; weights in models/. A fold is written when complete, so the same command
resumes. Nothing under the submitted results is changed.

Usage: python -m src.revision_train --exp reverse --device cuda [--dataset siena]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .chbmit_corpus import leave_one_subject_out
from .chbmit_prep import prepare
from .chbmit_run import inner_split, train_fold
from .config import RESULTS_ROOT, fold_seed
from .cross_dataset import CROSS_FOLD
from .datasets import corpus_builder
from .evaluate import metrics
from .models import build, count_params
from .multiverse import PIPELINE_ORDER
from .preprocess import PIPELINES, Pipeline, artifact_mask
from .train import best_blend_weight, softmax_np

OUT = RESULTS_ROOT / "revision"
BASE = 20260727
JOINT = ("late", "gated", "attention", "early")
OPERATORS = ("raw1d", "spec2d", *JOINT)
MATCHED = ("raw1d_matched", "spec2d_matched")
SAMPLE_SEEDS = (20260728, 20260729, 20260730)
# Twelve settings, the tuning budget of the classical models in src/revision_baselines.py.
HP = [(lr, wd) for lr in (1e-4, 3e-4, 1e-3, 3e-3) for wd in (1e-4, 1e-3, 1e-2)]
FACTORIAL = (
    Pipeline("F_1-40_robust", band=(1.0, 40.0), norm="robust"),
    Pipeline("F_1-40_z_gedai", band=(1.0, 40.0), ica="gedai"),
    Pipeline("F_0.5-40_robust_gedai", band=(0.5, 40.0), ica="gedai", norm="robust"),
    Pipeline("F_1-40_robust_gedai", band=(1.0, 40.0), ica="gedai", norm="robust"),
)


@dataclass
class Data:
    X1: torch.Tensor
    X2: torch.Tensor
    y: np.ndarray
    group: np.ndarray
    ok: np.ndarray                       # False: rejected by P4, not used for training
    parts: list = field(default_factory=list)      # index range of each corpus

    @property
    def Y(self):
        return torch.from_numpy(self.y)


def not_cached(*_):
    """Stands in for the signal steps. GEDAI depends on the machine and on how the build was
    run, so training must never build a missing corpus by itself."""
    raise SystemExit("corpus cache missing: build it with src.revision_corpora "
                     "and copy it to data/<dataset>/_cache")


def load(pipe: Pipeline, sources: list[tuple[str, int]], device: str) -> Data:
    """The corpora (dataset, sampling seed) one after another, prepared for training."""
    x1s, x2s, ys, gs, oks, parts, n = [], [], [], [], [], [], 0
    for ds, seed in sources:
        p, b = pipe.for_dataset(ds), corpus_builder(ds)
        c = b(verbose=False, seed=seed, signal_tag=p.signal_tag,
              signal_fn=not_cached if p.has_signal_steps else None)
        rej = artifact_mask(b(verbose=False, seed=seed)["X"]) if p.reject else np.zeros(len(c["y"]), bool)
        x1, x2, _ = prepare(c["X"], norm=p.norm)
        x1s.append(torch.from_numpy(x1).to(device))
        x2s.append(torch.from_numpy(x2).to(device))
        ys.append(c["y"]); oks.append(~rej)
        gs.append(np.char.add(f"{ds}_", c["group"].astype(str)))
        parts.append(np.arange(n, n + len(c["y"])))
        n += len(c["y"])
    return Data(torch.cat(x1s), torch.cat(x2s), np.concatenate(ys), np.concatenate(gs),
                np.concatenate(oks), parts)


class Runner:
    def __init__(self, args):
        self.a = args
        self.done = self.new = 0

    def fit(self, out, k, D: Data, tr, va, te, models, repeat, seed_fold, lr=1e-3, wd=1e-4,
            extra=None) -> None:
        """Train the models of one fold and store everything the analyses need."""
        f = out / f"fold{k}.npz"
        if f.exists():
            self.done += 1
            return
        if self.a.max_folds and self.new >= self.a.max_folds:
            raise SystemExit(f"stopped after {self.new} new folds (--max-folds)")
        assert not set(D.group[tr]) & set(D.group[va])
        assert not (set(D.group[tr]) | set(D.group[va])) & set(D.group[te])
        tr, va = tr[D.ok[tr]], va[D.ok[va]]
        t_all, keep, info = time.time(), {}, {}
        for m in models:
            t = time.time()
            prob, ti, vl = train_fold(m, D.X1, D.X2, D.Y, tr, va, te, 2, D.X1.shape[1],
                                      fold_seed(BASE, repeat, seed_fold, m.replace("_matched", "")),
                                      epochs=self.a.epochs, lr=lr, wd=wd, device=self.a.device,
                                      return_val_logits=True,
                                      save_path=out / "models" / f"fold{k}_{m}.pt")
            keep[m], keep[f"val_{m}"] = prob[:, 1], softmax_np(vl)[:, 1]
            keep[f"_l_{m}"] = vl
            info[m] = ti | {"sec": round(time.time() - t, 1),
                            "params": count_params(build(m, 2, in_ch=D.X1.shape[1]))}
        pair = next((p for p in (("raw1d", "spec2d"), MATCHED) if set(p) <= set(models)), None)
        if pair:
            w = best_blend_weight(keep[f"_l_{pair[0]}"], keep[f"_l_{pair[1]}"], D.y[va], 2)
            for pre in ("", "val_"):
                keep[pre + "score"] = w * keep[pre + pair[0]] + (1 - w) * keep[pre + pair[1]]
            info["score"] = {"blend_w": w,
                             "val_f1": metrics(D.y[va], two(keep["val_score"]), 2)["f1_macro"],
                             "sec": info[pair[0]]["sec"] + info[pair[1]]["sec"],
                             "params": info[pair[0]]["params"] + info[pair[1]]["params"]}
        keep = {m: v.astype(np.float32) for m, v in keep.items() if not m.startswith("_l_")}
        out.mkdir(parents=True, exist_ok=True)
        meta = {"repeat": repeat, "lr": lr, "wd": wd, "device": self.a.device,
                "epochs": self.a.epochs, "n_train": len(tr), "n_val": len(va),
                "val_subjects": sorted(set(D.group[va])), "n_train_subjects": len(set(D.group[tr])),
                "test_subjects": sorted(set(D.group[te])), "models": info} | (extra or {})
        (out / f"fold{k}.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
        tmp = out / f"fold{k}.tmp"
        with open(tmp, "wb") as fh:
            np.savez(fh, idx_te=te, y_te=D.y[te], group_te=D.group[te], idx_va=va, y_va=D.y[va], **keep)
        tmp.replace(f)
        self.new += 1
        print(f"{out.relative_to(OUT)} fold {k}: {time.time() - t_all:.0f}s", flush=True)


def two(p):
    return np.stack([1 - p, p], axis=1)


def folds(group):
    return [(te[0], tr, te) for tr, te in ((s[1], s[2]) for s in leave_one_subject_out(group))]


def other_validation(D, pool, avoid, n, rng):
    """n random subjects of the training pool, not the original validation group."""
    subs = sorted(set(D.group[pool]))
    while True:
        pick = set(rng.choice(subs, n, replace=False))
        if pick != avoid:
            m = np.isin(D.group[pool], list(pick))
            return pool[~m], pool[m]


def exp_check(R, ds):
    D = load(PIPELINES["P1"], [(ds, BASE)], R.a.device)
    _, trall, te = folds(D.group)[0]
    tr, va = inner_split(D.group, trall, D.y)
    old = np.load(RESULTS_ROOT / ds / "loso_P1_cuda" / "preds" / "fold0.npz")
    assert np.array_equal(old["idx_te"], te)
    out = OUT / "check" / ds / R.a.device
    R.fit(out, 0, D, tr, va, te, OPERATORS, 0, 0)
    new = np.load(out / "fold0.npz")
    for m in (*OPERATORS, "score"):
        print(f"  {m:10s} largest difference from the submitted run "
              f"{np.abs(new[m] - old[m][:, 1]).max():.2e}")


def exp_reverse(R, ds):
    for r in range(5):
        for p in PIPELINE_ORDER:
            out = OUT / "reverse" / "siena_to_chbmit" / f"{p}_r{r}"
            if (out / "fold0.npz").exists():
                continue
            D = load(PIPELINES[p], [("siena", BASE), ("chbmit", BASE)], R.a.device)
            tr, va = inner_split(D.group, D.parts[0], D.y)
            R.fit(out, 0, D, tr, va, D.parts[1], OPERATORS, r, CROSS_FOLD)
            if R.a.max_folds and R.new >= R.a.max_folds:
                return


def exp_reduced(R, ds):
    D = load(PIPELINES["P1"], [("chbmit", BASE), ("siena", BASE)], R.a.device)
    subs = sorted(set(D.group[D.parts[0]]))
    for s in range(3):
        pick = sorted(np.random.default_rng(BASE + s).choice(subs, 14, replace=False))
        pool = D.parts[0][np.isin(D.group[D.parts[0]], pick)]
        tr, va = inner_split(D.group, pool, D.y)
        for r in range(5):
            R.fit(OUT / "reduced" / "chbmit14_to_siena" / f"sel{s}_r{r}", 0, D, tr, va,
                  D.parts[1], OPERATORS, r, CROSS_FOLD, extra={"selection": pick})


def exp_matched(R, ds):
    D = load(PIPELINES["P1"], [(ds, BASE)], R.a.device)
    for r in range(5):
        for k, (_, trall, te) in enumerate(folds(D.group)):
            tr, va = inner_split(D.group, trall, D.y)
            R.fit(OUT / "matched" / ds / f"P1_r{r}", k, D, tr, va, te, MATCHED, r, k)


def exp_hpo(R, ds):
    D = load(PIPELINES["P1"], [(ds, BASE)], R.a.device)
    F = [(k, *inner_split(D.group, trall, D.y), te) for k, (_, trall, te) in enumerate(folds(D.group))]
    root = OUT / "hpo" / ds
    name = lambda c: f"lr{c[0]:g}_wd{c[1]:g}"
    for k, tr, va, te in F:
        for c in HP:
            R.fit(root / "search" / name(c), k, D, tr, va, te, OPERATORS, 0, k, *c)
        infos = {}
        for c in HP:
            j = root / "search" / name(c) / f"fold{k}.json"
            if not j.exists():
                return
            infos[c] = json.loads(j.read_text(encoding="utf-8"))["models"]
        # Ties go to the submitted setting, then to the order of the grid.
        best = {op: max(HP, key=lambda c: (infos[c][op]["val_f1"], c == (1e-3, 1e-4)))
                for op in (*JOINT, "score")}
        (root / "selected").mkdir(parents=True, exist_ok=True)
        (root / "selected" / f"fold{k}.json").write_text(
            json.dumps({op: {"lr": c[0], "wd": c[1]} for op, c in best.items()}), encoding="utf-8")
        for op, c in best.items():
            for r in (1, 2):
                R.fit(root / "final" / f"{op}_r{r}", k, D, tr, va, te,
                      ("raw1d", "spec2d") if op == "score" else (op,), r, k, *c)


def exp_sampling(R, ds):
    for s, seed in enumerate(SAMPLE_SEEDS):
        D = load(PIPELINES["P1"], [(ds, BASE), (ds, seed)], R.a.device)
        n0 = len(D.parts[0])
        same = np.sort(D.y[D.parts[0]]).tolist() == np.sort(D.y[D.parts[1]]).tolist()
        assert same and np.array_equal(D.group[:n0], D.group[n0:])
        for k, (_, _, te0) in enumerate(folds(D.group[:n0])):
            person = D.group[te0[0]]
            te = np.flatnonzero(D.group == person)            # original, then redrawn windows
            pool = [q[D.group[q] != person] for q in D.parts]
            tr0, va0 = inner_split(D.group, pool[0], D.y)
            avoid = set(D.group[va0])
            rng = np.random.default_rng([BASE, s, k])
            for cond, part, newval in (("B", 0, True), ("C", 1, False), ("D", 1, True)):
                if newval:
                    if cond == "B":
                        tr, va = other_validation(D, pool[0], avoid, len(avoid), rng)
                        chosen = set(D.group[va])
                    m = np.isin(D.group[pool[part]], list(chosen))
                else:
                    m = np.isin(D.group[pool[part]], list(avoid))
                R.fit(OUT / "sampling" / ds / f"{cond}_s{s}", k, D, pool[part][~m], pool[part][m],
                      te, OPERATORS, 0, k, extra={"n_original_test": len(te0), "sample_seed": seed})


def exp_factorial(R, ds):
    for pipe in FACTORIAL:
        D = load(pipe, [("chbmit", BASE)], R.a.device)
        for r in range(3):
            for k, (_, trall, te) in enumerate(folds(D.group)):
                tr, va = inner_split(D.group, trall, D.y)
                R.fit(OUT / "factorial" / "chbmit" / f"{pipe.name}_r{r}", k, D, tr, va, te,
                      OPERATORS, r, k, extra={"pipeline": pipe.describe()})


def exp_jackknife(R, ds):
    D = load(PIPELINES["P1"], [(ds, BASE)], R.a.device)
    F = folds(D.group)
    for j, (_, _, out_j) in enumerate(F):
        gone = D.group[out_j[0]]
        for k, (_, trall, te) in enumerate(F):
            if k == j:
                continue
            tr, va = inner_split(D.group, trall[D.group[trall] != gone], D.y)
            R.fit(OUT / "jackknife" / ds / f"without{j}", k, D, tr, va, te, OPERATORS, 0, k,
                  extra={"left_out": gone})


def main() -> None:
    exps = {k[4:]: v for k, v in globals().items() if k.startswith("exp_")}
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(exps))
    ap.add_argument("--dataset", default="siena", choices=["chbmit", "siena"],
                    help="for check, matched, hpo, sampling and jackknife")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--max-folds", type=int, default=None, help="stop after N new folds (tests)")
    ap.add_argument("--out", default=None, help="other output folder (tests)")
    a = ap.parse_args()
    if a.epochs != 60 and not a.out:
        raise SystemExit("--epochs other than 60 is for tests: give a separate --out")
    if a.out:
        global OUT
        from pathlib import Path
        OUT = Path(a.out).resolve()
    torch.set_num_threads(a.threads)
    if a.device == "cuda":                       # as in chbmit_run
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda: no CUDA device")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    R = Runner(a)
    exps[a.exp](R, a.dataset)
    print(f"{a.exp} {a.dataset}: {R.new} folds trained, {R.done} already there")


if __name__ == "__main__":
    main()
