"""Corpus caches needed by src/revision_train.py that the submission did not have.

1. P1 windows with the non-ictal windows drawn again (three sampling seeds, both datasets).
2. CHB-MIT with a 1 to 40 Hz band-pass followed by GEDAI, for the factorial experiment.

GEDAI depends on the machine (docs/ICA_REPRO.md), so 2 must be built on the machine that
built the P6 caches, with the same six worker processes; there it repeated exactly.
Caches are written once and then read, so the command can be started again.

Usage: python -m src.revision_corpora
"""
from __future__ import annotations

import time

from .datasets import corpus_builder
from .preprocess import PIPELINES
from .revision_train import FACTORIAL, SAMPLE_SEEDS


def main() -> None:
    p1 = PIPELINES["P1"]
    for ds in ("siena", "chbmit"):
        for seed in SAMPLE_SEEDS:
            t = time.time()
            extra = {"n_jobs": 4} if ds == "chbmit" else {}
            c = corpus_builder(ds)(verbose=False, seed=seed, signal_fn=p1.apply_signal,
                                   signal_tag=p1.signal_tag, **extra)
            print(f"{ds} seed {seed}: {c['X'].shape}, {time.time() - t:.0f}s", flush=True)
    g = next(p for p in FACTORIAL if p.name == "F_1-40_z_gedai")
    t = time.time()
    c = corpus_builder("chbmit")(verbose=True, signal_fn=g.apply_signal, signal_tag=g.signal_tag,
                                 n_jobs=6)
    print(f"{g.signal_tag}: {c['X'].shape}, {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
