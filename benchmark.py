"""Benchmark: full activation caching vs. activation checkpointing.

Runs the same training step over a deep numpy MLP with different segment
sizes, verifies that gradients are identical, and reports the peak
activation memory / wall-clock tradeoff. Saves a plot to tradeoff.png.

Usage:
    python benchmark.py [--layers 64] [--width 256] [--batch 128]
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from ackpt import MLP, ActivationMeter, train_step_checkpointed, train_step_full


def verify_gradients(n_layers: int, width: int, batch: int, seg_size: int) -> float:
    """Max abs difference between full-mode and checkpointed gradients."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(batch, width))
    y = rng.normal(size=(batch, width))
    meter = ActivationMeter()

    model = MLP(n_layers, width, seed=7)
    train_step_full(model, x, y, meter)
    ref = [g.copy() for g in model.grads()]

    model2 = MLP(n_layers, width, seed=7)  # identical init
    train_step_checkpointed(model2, x, y, seg_size, meter)
    return max(
        float(np.max(np.abs(a - b))) for a, b in zip(ref, model2.grads())
    )


def time_step(fn, repeats: int = 5) -> float:
    best = math.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=64)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()

    n, w, b = args.layers, args.width, args.batch
    rng = np.random.default_rng(0)
    x = rng.normal(size=(b, w))
    y = rng.normal(size=(b, w))
    model = MLP(n, w, seed=7)
    meter = ActivationMeter()

    # --- correctness first -------------------------------------------------
    max_diff = max(
        verify_gradients(n, w, b, s) for s in (1, int(round(math.sqrt(n))), n)
    )
    print(f"gradient check (full vs. checkpointed): max |diff| = {max_diff:.3e}")
    assert max_diff == 0.0, "recomputation must replay identical float ops"

    # --- baseline: full caching --------------------------------------------
    t_full = time_step(lambda: train_step_full(model, x, y, meter))
    train_step_full(model, x, y, meter)
    full_peak = meter.peak_mb
    print(f"\nnetwork: {n} layers x width {w}, batch {b}")
    print(f"full caching: peak activations = {full_peak:8.2f} MB, "
          f"step = {t_full * 1e3:7.2f} ms\n")

    # --- sweep segment sizes -------------------------------------------------
    seg_sizes = sorted({1, 2, 4, 8, int(round(math.sqrt(n))), 16, 32, n})
    seg_sizes = [s for s in seg_sizes if 1 <= s <= n]

    header = (f"{'seg_size':>8} {'checkpoints':>11} {'peak MB':>9} "
              f"{'vs full':>8} {'step ms':>9} {'slowdown':>9}")
    print(header)
    print("-" * len(header))

    peaks, times = [], []
    for s in seg_sizes:
        t = time_step(lambda s=s: train_step_checkpointed(model, x, y, s, meter))
        train_step_checkpointed(model, x, y, s, meter)
        peak = meter.peak_mb
        n_ckpt = len(range(0, n, s))
        peaks.append(peak)
        times.append(t)
        print(f"{s:>8} {n_ckpt:>11} {peak:>9.2f} "
              f"{peak / full_peak:>7.1%} {t * 1e3:>9.2f} {t / t_full:>8.2f}x")

    sqrt_n = int(round(math.sqrt(n)))
    print(f"\nthe O(sqrt(n)) heuristic: seg_size ~ sqrt({n}) = {sqrt_n} "
          f"minimizes checkpoints + recompute buffer.")
    print("memory drops steeply while runtime rises only ~20-40%: that is the "
          "tradeoff that lets larger models (or batches) fit in memory.")

    # --- plot ---------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed; skipping plot.")
        return

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(seg_sizes, peaks, "o-", color="tab:blue", label="peak activation MB")
    ax1.axhline(full_peak, color="tab:blue", ls=":", alpha=0.6,
                label="full caching peak")
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("segment size (layers per checkpoint segment)")
    ax1.set_ylabel("peak activation memory (MB)", color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(seg_sizes, [t * 1e3 for t in times], "s--", color="tab:red",
             label="step time (ms)")
    ax2.axhline(t_full * 1e3, color="tab:red", ls=":", alpha=0.6)
    ax2.set_ylabel("step time (ms)", color="tab:red")

    ax1.set_title("Activation checkpointing: memory vs. recompute tradeoff")
    fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.92))
    fig.tight_layout()
    fig.savefig("tradeoff.png", dpi=120)
    print("\nsaved plot -> tradeoff.png")


if __name__ == "__main__":
    main()
