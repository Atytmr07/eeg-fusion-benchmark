"""Computational cost of every model of the benchmark, measured on one machine.

Written for the revision (computational complexity). For each model:

  - parameters, model size, and multiply-accumulates (MACs) of one 10 s window. MACs are
    counted with forward hooks on every convolution and linear layer and checked against
    PyTorch's own counter (torch.utils.flop_counter, which counts 2 FLOPs per MAC).
    Normalisation, activation, pooling and additions are not counted, as is usual.
  - inference latency of one window (batch 1) and throughput (batch 256), on the CPU and,
    if there is one, on the GPU. GPU timings wait for the device (cuda.synchronize).
  - time of one training step (batch 32, the benchmark's optimiser and loss) and the time
    of one epoch it implies for the median LOSO training set.
  - peak GPU memory of a training step and of inference (torch.cuda.max_memory_allocated).
  - the preprocessing every deep model shares (z-score and log-STFT of one window) and the
    features of the classical baselines.

Score fusion is not a network of its own: it is raw1d and spec2d run one after the other,
and it is measured that way.

The inputs are random numbers of the corpus's shape, so no EEG data is needed; the time of
a forward pass does not depend on the values. Models are timed in a new random order in
every round, so that a slow drift of the machine does not favour one of them. The spread
between rounds is reported: if it is large, something else was running and the measurement
should be repeated.

RUN THIS ON AN OTHERWISE IDLE MACHINE.

The training times actually observed in the multiverse runs are summarised from the stored
perfold.csv files into observed_training.csv. They include early stopping, so they depend
on how many epochs each model needed, and the machine may not have been idle.

Usage:  python -m src.revision_cost                      # CPU, and GPU if available
        python -m src.revision_cost --devices cpu --quick   # short test
Output: results_v2/revision/cost/ (model_cost.csv, latency.csv, training.csv, memory.csv,
        preprocessing.csv, observed_training.csv, meta.json)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

from .baselines import make_clf
from .chbmit_baselines import logvar_features, shallow_features
from .chbmit_prep import prepare
from .chbmit_run import DEFAULT_MODELS
from .config import RESULTS_ROOT, runtime_env
from .models import build, count_params

OUT = RESULTS_ROOT / "revision" / "cost"
IN_CH, N_TIME = 18, 2560
NCLS = 2
PARTS = {m: (m,) for m in DEFAULT_MODELS} | {"score": ("raw1d", "spec2d")}
TRAIN_BATCH = 32
THROUGHPUT_BATCH = 256


def networks(name: str, device: str = "cpu") -> list[nn.Module]:
    """The network(s) a model consists of: one, or two for score fusion."""
    torch.manual_seed(0)
    return [build(p, NCLS, in_ch=IN_CH).to(device) for p in PARTS[name]]


def inputs(n: int, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """n random windows, through the benchmark's own preprocessing."""
    x = np.random.default_rng(0).normal(0, 50, (n, IN_CH, N_TIME)).astype(np.float32)
    x1, x2, _ = prepare(x)
    return torch.from_numpy(x1).to(device), torch.from_numpy(x2).to(device)


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


# --- Parameters and MACs ------------------------------------------------------------------

def macs(net: nn.Module, x1: torch.Tensor, x2: torch.Tensor) -> int:
    """MACs of one forward pass, from the output shape of every weighted layer."""
    total = 0

    def hook(m, _, out):
        nonlocal total
        if isinstance(m, nn.Linear):
            total += out.numel() * m.in_features
        else:                                   # every output value sees one kernel
            total += out.numel() * m.weight[0].numel()

    handles = [m.register_forward_hook(hook) for m in net.modules()
               if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        net(x1, x2)
    for h in handles:
        h.remove()
    return total


def complexity() -> pd.DataFrame:
    from torch.utils.flop_counter import FlopCounterMode
    x1, x2 = inputs(1)
    rows = []
    for name in DEFAULT_MODELS:
        nets = [n.eval() for n in networks(name)]
        mac = sum(macs(n, x1, x2) for n in nets)
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            for n in nets:
                n(x1, x2)
        if fc.get_total_flops() != 2 * mac:
            raise SystemExit(f"{name}: hook count {2 * mac} and PyTorch's count "
                             f"{fc.get_total_flops()} disagree")
        size = sum(t.numel() * t.element_size() for n in nets for t in n.state_dict().values())
        rows.append({"model": name, "params": sum(count_params(n) for n in nets),
                     "size_kb": round(size / 1024, 1), "mmacs": round(mac / 1e6, 3),
                     "mflops": round(2 * mac / 1e6, 3)})
    for name, k in (("logvar", IN_CH + 1), ("shallow", 7 * IN_CH + 1)):
        rows.append({"model": name, "params": k, "size_kb": round(8 * k / 1024, 2),
                     "mmacs": round((k - 1) / 1e6, 6), "mflops": round(2 * (k - 1) / 1e6, 6)})
    return pd.DataFrame(rows)


# --- Timing ---------------------------------------------------------------------------------

def timed(fn, n: int, warmup: int, device: str) -> np.ndarray:
    """Milliseconds of n calls after warmup calls."""
    for _ in range(warmup):
        fn()
    sync(device)
    out = np.empty(n)
    for i in range(n):
        t0 = time.perf_counter()
        fn()
        sync(device)
        out[i] = 1e3 * (time.perf_counter() - t0)
    return out


def summarise(rounds: list[np.ndarray]) -> dict:
    x = np.concatenate(rounds)
    med = np.array([np.median(r) for r in rounds])
    return {"ms_median": np.median(x), "ms_q25": np.percentile(x, 25),
            "ms_q75": np.percentile(x, 75), "ms_p95": np.percentile(x, 95),
            "n": len(x), "round_spread": (med.max() - med.min()) / np.median(med)}


def in_rounds(jobs: dict, rounds: int, n: int, warmup: int, device: str) -> dict:
    """Time every job in every round, in a new random order each round."""
    rng = np.random.default_rng(1)
    got: dict = {k: [] for k in jobs}
    for _ in range(rounds):
        for k in rng.permutation(list(jobs)):
            got[str(k)].append(timed(jobs[str(k)], n, warmup, device))
    return {k: summarise(v) for k, v in got.items()}


def latency(device: str, threads: int, rounds: int, n1: int, n256: int) -> list[dict]:
    rows = []
    for batch, n in ((1, n1), (THROUGHPUT_BATCH, n256)):
        x1, x2 = inputs(batch, device)

        def job(nets):
            def run():
                with torch.inference_mode():
                    for net in nets:
                        net(x1, x2)
            return run

        jobs = {m: job([net.eval() for net in networks(m, device)]) for m in DEFAULT_MODELS}
        for m, s in in_rounds(jobs, rounds, n, max(3, n // 10), device).items():
            rows.append({"device": device, "threads": threads, "batch": batch, "model": m, **s,
                         "windows_per_s": 1e3 * batch / s["ms_median"]})
    return rows


def training_step(name: str, device: str):
    """One optimiser step per network, as in src/chbmit_run.py: train_fold."""
    x1, x2 = inputs(TRAIN_BATCH, device)
    y = torch.arange(TRAIN_BATCH, device=device) % 5 == 0       # 1:4, like the corpus
    y = y.long()
    lossf = nn.CrossEntropyLoss(weight=torch.tensor([0.625, 2.5], device=device))
    nets = [n.train() for n in networks(name, device)]
    opts = [torch.optim.AdamW(n.parameters(), lr=1e-3, weight_decay=1e-4) for n in nets]

    def run():
        for net, opt in zip(nets, opts):
            opt.zero_grad()
            lossf(net(x1, x2), y).backward()
            opt.step()
    return run


def training(device: str, threads: int, rounds: int, n: int, n_train: int) -> list[dict]:
    jobs = {m: training_step(m, device) for m in DEFAULT_MODELS}
    steps = int(np.ceil(n_train / TRAIN_BATCH))
    return [{"device": device, "threads": threads, "batch": TRAIN_BATCH, "model": m, **s,
             "steps_per_epoch": steps, "s_per_epoch": s["ms_median"] * steps / 1e3}
            for m, s in in_rounds(jobs, rounds, n, max(3, n // 5), device).items()]


def gpu_memory() -> list[dict]:
    """Peak allocated GPU memory, each case measured from an empty device."""
    rows = []
    for name in DEFAULT_MODELS:
        row = {"model": name}
        for what in ("train_b32", "infer_b1", "infer_b256"):
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            if what == "train_b32":
                step = training_step(name, "cuda")
                for _ in range(3):
                    step()
                del step
            else:
                x1, x2 = inputs(int(what.split("_b")[1]), "cuda")
                nets = [n.eval() for n in networks(name, "cuda")]
                with torch.inference_mode():
                    for net in nets:
                        net(x1, x2)
                del x1, x2, nets
            torch.cuda.synchronize()
            row[f"{what}_mb"] = round((torch.cuda.max_memory_allocated() - base) / 2**20, 1)
        rows.append(row)
    return rows


def preprocessing(threads: int, rounds: int, n: int) -> list[dict]:
    """What has to happen to one raw window before a model sees it (CPU)."""
    rng = np.random.default_rng(0)
    x = rng.normal(0, 50, (1, IN_CH, N_TIME)).astype(np.float32)
    y = np.arange(200) % 5 == 0
    clfs = {}
    for name, k in (("logvar", IN_CH), ("shallow", 7 * IN_CH)):
        clfs[name] = make_clf().fit(rng.normal(size=(200, k)), y.astype(int))
    jobs = {
        "deep models: z-score + log-STFT": lambda: prepare(x),
        "logvar: features + classifier":
            lambda: clfs["logvar"].predict_proba(logvar_features(x)),
        "shallow: features + classifier":
            lambda: clfs["shallow"].predict_proba(shallow_features(x)),
    }
    return [{"device": "cpu", "threads": threads, "step": k, **s}
            for k, s in in_rounds(jobs, rounds, n, max(3, n // 10), "cpu").items()]


# --- What the multiverse runs recorded -------------------------------------------------------

def observed_training() -> pd.DataFrame:
    """Training time per fold in the stored GPU runs (nine pipelines, five seed sets)."""
    rows = []
    for ds in ("chbmit", "siena"):
        d = pd.concat([pd.read_csv(f, usecols=["model", "fold", "sec", "epochs_run"]).assign(
                       run=f.parent.name)
                       for f in sorted((RESULTS_ROOT / ds).glob("loso_P*_cuda/perfold.csv"))])
        w = d.pivot_table(index=["run", "fold"], columns="model", values=["sec", "epochs_run"])
        for c in ("sec", "epochs_run"):        # score fusion trains both branches
            w[(c, "score")] = w[(c, "raw1d")] + w[(c, "spec2d")]
        for m in (*DEFAULT_MODELS, "logvar", "shallow"):
            s, e = w[("sec", m)], w[("epochs_run", m)]
            rows.append({"dataset": ds, "model": m, "folds": int(s.notna().sum()),
                         "s_per_fold_median": s.median(), "s_per_fold_q25": s.quantile(.25),
                         "s_per_fold_q75": s.quantile(.75), "epochs_median": e.median(),
                         "s_per_epoch_median": (s / e).median() if e.median() > 0 else np.nan,
                         "gpu_hours_all_runs": s.sum() / 3600})
    return pd.DataFrame(rows)


def median_train_windows() -> int:
    p = pd.read_csv(RESULTS_ROOT / "audit" / "partitions_chbmit.csv")
    return int(p.train_windows.median())


def gpu_state() -> str | None:
    """nvidia-smi's view of the GPU before the measurement: is it idle?"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,"
                            "memory.used,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
        return r.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", nargs="*", choices=["cpu", "cuda"], default=None)
    ap.add_argument("--threads", nargs="*", type=int, default=[1, 16],
                    help="CPU thread counts to measure (16 is the benchmark's setting)")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="few repetitions, to test the script")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    devices = args.devices or (["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    if "cuda" in devices:
        # The settings of the training runs (src/chbmit_run.py), so that times are comparable.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        warnings.filterwarnings("ignore", message=".*deterministic.*")
    threads = sorted({min(t, os.cpu_count() or 1) for t in args.threads})
    rounds = 2 if args.quick else args.rounds
    k = 10 if args.quick else 1
    args.out.mkdir(parents=True, exist_ok=True)
    before, t_start = gpu_state(), time.time()
    if before:
        print(f"GPU before the measurement: {before}")

    def save(df: pd.DataFrame, name: str) -> pd.DataFrame:
        df.round(4).to_csv(args.out / name, index=False)
        print(f"\n{name}\n{df.round(3).to_string(index=False)}")
        return df

    save(complexity(), "model_cost.csv")
    save(observed_training(), "observed_training.csv")
    n_train = median_train_windows()
    lat, tra, pre = [], [], []
    for t in threads if "cpu" in devices else []:
        torch.set_num_threads(t)
        print(f"\nCPU, {t} thread(s)...")
        lat += latency("cpu", t, rounds, 100 // k, 10 // min(k, 5))
        tra += training("cpu", t, rounds, 20 // min(k, 5), n_train)
        pre += preprocessing(t, rounds, 100 // k)
    if "cuda" in devices:
        torch.set_num_threads(threads[-1])
        print("\nGPU...")
        lat += latency("cuda", threads[-1], rounds, 500 // k, 100 // k)
        tra += training("cuda", threads[-1], rounds, 100 // k, n_train)
        save(pd.DataFrame(gpu_memory()), "memory.csv")
    save(pd.DataFrame(lat), "latency.csv")
    save(pd.DataFrame(tra), "training.csv")
    if pre:
        save(pd.DataFrame(pre), "preprocessing.csv")

    noisy = [f"{r['device']} t{r['threads']} b{r['batch']} {r['model']}"
             for r in lat + tra if r["round_spread"] > 0.2]
    meta = {"window": [IN_CH, N_TIME], "n_train_windows": n_train, "rounds": rounds,
            "quick": args.quick, "devices": devices, "threads": threads,
            "cuda_device": torch.cuda.get_device_name(0) if "cuda" in devices else None,
            "gpu_before": before, "round_spread_above_20_percent": noisy,
            "env": runtime_env(), "elapsed_s": round(time.time() - t_start, 1)}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if noisy:
        print(f"\nWARNING: {len(noisy)} of {len(lat + tra)} measurements varied by more than "
              f"20 percent between rounds. Was the machine idle? See meta.json.")
    print(f"\nsaved: {args.out}  ({meta['elapsed_s']:.0f} s)")


if __name__ == "__main__":
    main()
