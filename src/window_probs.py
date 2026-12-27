"""Window probabilities of every saved LOSO model on complete recordings.

src/events.py applies the saved models to every 10 s window but keeps only event counts.
This module keeps the probabilities, so that metrics at the natural prevalence, thresholds
chosen on validation persons, temporal post-processing and operating points at a common
false alarm rate can all be computed without another pass over the recordings.

Each recording is read and preprocessed once. Every fold in which its person is the test
person or one of the inner validation persons then predicts all of its windows, with every
seed set. The validation persons are those of src/chbmit_run.py (inner_split), so nothing
chosen on them uses the test person.

Output, one file per recording:
  results_v2/revision/window_probs/<dataset>_<pipeline>/<recording>.npz
    y, t0          window labels and start times (s)
    hours, limit_s recording length; scored length where a Siena decision cuts it, else NaN
    seizures       (k, 2) annotated start and end (s)
    folds, is_test folds that predicted the recording, and whether as the test person
    probs          (seed set, fold, model, window), ictal probability, float32;
                   NaN for the wide controls on validation persons (not needed there)
    logvar, shallow  the classical features of every window
    check          largest difference from the saved test predictions of the same windows
Existing files are skipped, so an interrupted run resumes at the recording it was in.
Score fusion is not stored: it is w * raw1d + (1 - w) * spec2d with w from perfold.csv.

Usage: python -m src.window_probs --dataset chbmit --pipeline P1 [--jobs 2] [--threads 12]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from .chbmit import plan_windows
from .chbmit_baselines import logvar_features, shallow_features
from .chbmit_corpus import build_corpus, leave_one_subject_out
from .chbmit_prep import prepare
from .chbmit_run import inner_split
from .config import RESULTS_ROOT
from .events import DEEP, WIN_S, load_fold_models, person_recordings, predict, recording_windows
from .preprocess import PIPELINES
from .run_queue import tag_for

OUT = RESULTS_ROOT / "revision" / "window_probs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="chbmit", choices=["chbmit", "siena"])
    ap.add_argument("--pipeline", default="P0", choices=list(PIPELINES))
    ap.add_argument("--repeats", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--test-only", action="store_true",
                    help="no predictions for the validation persons")
    ap.add_argument("--limit", type=int, default=None, help="first N recordings (quick check)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    pipe = PIPELINES[args.pipeline].for_dataset(args.dataset)
    tags = [tag_for(pipe.name, r, "cuda") for r in args.repeats]
    dirs = [RESULTS_ROOT / args.dataset / t for t in tags]
    if args.dataset == "chbmit":
        build = build_corpus
    else:
        from .datasets import corpus_builder
        build = corpus_builder(args.dataset)
    corpus = build(verbose=False, signal_fn=pipe.apply_signal if pipe.has_signal_steps else None,
                   signal_tag=pipe.signal_tag)
    y, group, case = corpus["y"], corpus["group"], corpus["subject"]
    record, t0c = corpus["record"], corpus["t0"].astype(float)
    decisions = corpus["info"].get("decisions") if args.dataset == "siena" else None

    # person -> [(fold, is_test)]
    roles: dict[str, list[tuple[int, bool]]] = {}
    saved = {}
    splits = list(leave_one_subject_out(group))
    for fi, (_, tr_all, te) in enumerate(splits):
        _, va = inner_split(group, tr_all, y)
        cases = ",".join(sorted(set(case[te])))
        for d in dirs:
            pf = pd.read_csv(d / "perfold.csv")
            held = set(pf.loc[pf.fold == fi, "test_subjects"].astype(str))
            if held != {cases}:
                raise SystemExit(f"{d.name}: fold {fi} tested {held}, the corpus gives {cases}")
        for c in sorted(set(case[te])):
            roles.setdefault(c, []).append((fi, True))
        for c in [] if args.test_only else sorted(set(case[va])):
            roles.setdefault(c, []).append((fi, False))
        saved[fi] = [np.load(d / "preds" / f"fold{fi}.npz") for d in dirs]
    models = {fi: [load_fold_models(d, fi, "cpu") for d in dirs] for fi in range(len(splits))}

    out = OUT / f"{args.dataset}_{pipe.name}"
    out.mkdir(parents=True, exist_ok=True)
    recs = [(c, *r) for c in sorted(roles) for r in person_recordings(args.dataset, [c], decisions)]
    if args.limit:
        recs = recs[:args.limit]
    todo = [r for r in recs if not (out / f"{r[1].stem}.npz").exists()]
    print(f"{args.dataset} {pipe.name}: {len(recs)} recordings, {len(todo)} to do, "
          f"{len(tags)} seed sets", flush=True)

    t_start, queue, pending = time.time(), list(todo), []
    with ProcessPoolExecutor(args.jobs) as pool:
        def submit():
            if queue:
                r = queue.pop(0)
                pending.append((r, pool.submit(recording_windows, r[1], pipe.name, args.dataset)))
        for _ in range(2 * args.jobs):
            submit()
        n = 0
        while pending:
            (c, path, seiz, limit), fut = pending.pop(0)
            submit()
            windows, t0, hours = fut.result()
            lab, tl = plan_windows(path, seiz, WIN_S)
            k = min(len(lab), len(t0))
            if abs(len(lab) - len(t0)) > 1 or not np.allclose(tl[:k], t0[:k], atol=1e-2):
                raise SystemExit(f"{path.name}: labels and windows do not line up")
            windows, t0, lab = windows[:k], t0[:k], lab[:k]
            x1, x2, _ = prepare(windows, norm=pipe.norm)
            x1, x2 = torch.from_numpy(x1), torch.from_numpy(x2)
            rl = roles[c]
            P = np.full((len(tags), len(rl), len(DEEP), k), np.nan, np.float32)
            check = 0.0
            for j, (fi, is_test) in enumerate(rl):
                for s in range(len(tags)):
                    for m, name in enumerate(DEEP):
                        if not is_test and name.endswith("_wide"):
                            continue
                        P[s, j, m] = predict(models[fi][s][name], x1, x2, "cpu")
                    if is_test:
                        z = saved[fi][s]
                        rows = np.flatnonzero(record[z["idx_te"]] == path.name)
                        if len(rows):
                            w = np.searchsorted(t0, t0c[z["idx_te"][rows]] - 1e-2)
                            if not np.array_equal(lab[w], z["y_te"][rows]):
                                raise SystemExit(f"{path.name}: labels differ from the corpus")
                            for m, name in enumerate(DEEP):
                                check = max(check, float(np.abs(P[s, j, m][w]
                                                                - z[name][rows, 1]).max()))
            tmp = out / f"{path.stem}.tmp"
            with open(tmp, "wb") as fh:
                np.savez_compressed(
                    fh, y=lab.astype(np.int8), t0=t0, hours=hours, case=c,
                    limit_s=np.nan if limit is None else limit,
                    seizures=np.array([(z.start_s, z.end_s) for z in seiz], float).reshape(-1, 2),
                    folds=[f for f, _ in rl], is_test=[t for _, t in rl], probs=P,
                    seed_sets=args.repeats, models=DEEP, check=check,
                    logvar=logvar_features(windows).astype(np.float32),
                    shallow=shallow_features(windows).astype(np.float32))
            tmp.replace(out / f"{path.stem}.npz")
            n += 1
            el = time.time() - t_start
            print(f"[{n}/{len(todo)}] {path.name} {k} windows, {len(rl)} folds, "
                  f"check {check:.1e}, {el / 60:.1f} min, left {el / n * (len(todo) - n) / 3600:.1f} h"
                  + ("  WARNING: differs from the saved predictions" if check > 0.01 else ""),
                  flush=True)
    if not args.limit:
        (out / "meta.json").write_text(json.dumps(
            {"dataset": args.dataset, "pipeline": pipe.describe(), "runs": tags,
             "models": DEEP, "test_only": args.test_only, "recordings": len(recs), "window_s": WIN_S}, indent=2),
            encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
