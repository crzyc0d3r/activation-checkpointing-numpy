# Activation checkpointing in NumPy

A pure-numpy demonstration of **activation checkpointing** (also called
gradient checkpointing or activation recomputation) — the memory-saving
technique used in training essentially every large model, including the
GPT and LLaMA families ([PyTorch's `torch.utils.checkpoint`](https://pytorch.org/docs/stable/checkpoint.html)
implements the same idea; the original formulation is
["Training Deep Nets with Sublinear Memory Cost"](https://arxiv.org/abs/1604.06174)).

## Why it works

Standard backprop keeps **every** intermediate activation alive from the
forward pass until backprop consumes it, so activation memory grows
linearly with depth. Checkpointing exploits two facts:

1. A layer's activations can be recomputed from the previous layer's
   activations alone.
2. Updating a layer's weights needs only that layer's input activation
   and the running gradient arriving from the next layer.

So instead of caching all `n` activations, the network is split into
segments; only each segment's **input activation** ("checkpoint") is
stored during the forward pass. During backprop, each segment recomputes
its interior activations from its checkpoint just in time, uses them, and
frees them. For $`n`$ equal-sized layers, setting the segment length near $`\sqrt n`$
reduces peak activation storage from $`O(n)`$ to $`O(\sqrt n)`$ at the cost
of roughly one extra forward pass.

The two modes use the same deterministic layers. The benchmark tracks
activation bytes and checks that recomputing the forward operations
reproduces the baseline gradients.

## Code map

| File | What it does |
|---|---|
| `ackpt/layers.py` | `Dense` layer (backward takes activations as arguments — the key design that lets one layer serve both modes) and the `MLP` stack |
| `ackpt/memory.py` | `ActivationMeter`: explicit alloc/free accounting of activation bytes, tracks the peak |
| `ackpt/train.py` | `train_step_full` (cache everything) and `train_step_checkpointed` (store segment inputs, recompute interiors during backprop) |
| `benchmark.py` | Gradient-equality check, segment-size sweep, memory/time table, `tradeoff.png` plot |
| `requirements.txt` | numpy + matplotlib |

## How a checkpointed step flows

![Activation checkpointing in NumPy workflow from Forward pass to Gradients identical to](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python benchmark.py                 # defaults: 64 layers, width 256, batch 128
python benchmark.py --layers 128    # deeper network, bigger effect
```

Expected output: a gradient check reporting `max |diff| = 0.000e+00`,
then a table like

```
seg_size checkpoints   peak MB  vs full   step ms  slowdown
       1          64     16.00   100.0%      x.xx     1.00x
       8           8      3.75    23.4%      x.xx     ~1.3x
      64           1     16.00   100.0%      x.xx     ~1.9x
```

Setting `seg_size = 1` reproduces full caching. For segment size $`k`$,
the number of activations held at once scales like $`n/k+k`$. The first
term counts checkpoints and the second estimates space for the current
segment. Their sum is smallest near $`k=\sqrt n`$. Compare measured memory
and runtime across segment sizes in `tradeoff.png`.
