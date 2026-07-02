# activation-checkpointing-numpy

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
frees them. With segments of size `~sqrt(n)`, peak activation memory
drops from `O(n)` to `O(sqrt(n))` at the cost of roughly one extra
forward pass (~20–40% slower steps in practice) — and the freed memory
often allows a larger batch size, clawing that time back.

This repo implements both training modes over the *same* layer code,
meters activation bytes explicitly, and verifies the gradients are
**bitwise identical** — recomputation replays exactly the same
floating-point operations, so checkpointing is a pure memory/runtime
trade, never an accuracy trade.

## Code map

| File | What it does |
|---|---|
| `ackpt/layers.py` | `Dense` layer (backward takes activations as arguments — the key design that lets one layer serve both modes) and the `MLP` stack |
| `ackpt/memory.py` | `ActivationMeter`: explicit alloc/free accounting of activation bytes, tracks the peak |
| `ackpt/train.py` | `train_step_full` (cache everything) and `train_step_checkpointed` (store segment inputs, recompute interiors during backprop) |
| `benchmark.py` | Gradient-equality check, segment-size sweep, memory/time table, `tradeoff.png` plot |
| `requirements.txt` | numpy + matplotlib |

## How a checkpointed step flows

```mermaid
flowchart TD
    A[Forward pass] --> B{Layer output is a<br/>segment boundary?}
    B -- yes --> C[Keep as checkpoint]
    B -- no --> D[Use once, then free]
    C --> E[Loss at network output]
    D --> E
    E --> F[Backward: take last segment]
    F --> G[Recompute interior activations<br/>from the segment's checkpoint]
    G --> H[Backprop through segment,<br/>accumulate dW, db]
    H --> I[Free recomputed activations<br/>and the segment's output]
    I --> J{More segments?}
    J -- yes --> F
    J -- no --> K[Gradients identical to<br/>full-caching backprop]
```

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

`seg_size = 1` reproduces full caching exactly. Peak memory is
**U-shaped**: it is the sum of stored checkpoints (`~n/seg_size`) and the
segment being rematerialized during backprop (`~seg_size`), so both
extremes are bad and the minimum sits at `seg_size ~ sqrt(n)` — the
classic `O(sqrt(n))` result. Runtime, meanwhile, rises monotonically with
`seg_size` as more activations get recomputed. The plot in `tradeoff.png`
overlays both curves across segment sizes.
