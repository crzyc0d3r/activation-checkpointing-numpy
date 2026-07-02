"""Two training-step implementations over the same MLP.

``train_step_full``          — caches every intermediate activation
                               (the textbook backprop memory profile).
``train_step_checkpointed``  — divides the network into segments of
                               ``seg_size`` layers, stores only each
                               segment's input activation during the
                               forward pass, and recomputes the interior
                               activations segment-by-segment during
                               backprop.

Both produce *bitwise identical* parameter gradients, because the
recomputation replays exactly the same floating-point operations.
"""

from __future__ import annotations

import numpy as np

from .layers import MLP
from .memory import ActivationMeter


def _mse_loss_and_grad(pred: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    diff = pred - y
    loss = float(np.mean(diff * diff))
    grad = (2.0 / diff.size) * diff
    return loss, grad


def train_step_full(model: MLP, x: np.ndarray, y: np.ndarray, meter: ActivationMeter) -> float:
    """Forward + backward with every activation cached."""
    meter.reset()
    model.zero_grads()

    acts = [x]  # the input batch exists in both modes and is not metered
    for layer in model.layers:
        a = layer.forward(acts[-1])
        meter.alloc(a)
        acts.append(a)

    loss, grad = _mse_loss_and_grad(acts[-1], y)

    for i in reversed(range(len(model.layers))):
        grad = model.layers[i].backward(acts[i], acts[i + 1], grad)
        meter.free(acts[i + 1])
    return loss


def train_step_checkpointed(
    model: MLP,
    x: np.ndarray,
    y: np.ndarray,
    seg_size: int,
    meter: ActivationMeter,
) -> float:
    """Forward + backward with segment-wise activation checkpointing.

    seg_size = 1            -> every activation is a checkpoint (== full mode)
    seg_size = n_layers     -> only the input is kept; everything recomputed
    seg_size ~ sqrt(n)      -> the classic O(sqrt(n)) memory sweet spot
    """
    meter.reset()
    model.zero_grads()

    n = len(model.layers)
    seg_starts = list(range(0, n, seg_size))
    seg_start_set = set(seg_starts)

    # ---- forward pass: keep only segment-input activations -------------
    checkpoints: dict[int, np.ndarray] = {0: x}
    a = x
    for i, layer in enumerate(model.layers):
        a_new = layer.forward(a)
        meter.alloc(a_new)
        if (i + 1) in seg_start_set:
            checkpoints[i + 1] = a_new  # input to the next segment
        # activation i is no longer needed for the forward pass;
        # keep it only if it is a checkpoint (x itself is never metered)
        if i != 0 and i not in seg_start_set:
            meter.free(a)
        a = a_new
    # `a` is now the model output; it stays alive for the loss/backward.

    loss, grad = _mse_loss_and_grad(a, y)

    # ---- backward pass: recompute inside each segment, last to first ---
    for s_idx in reversed(range(len(seg_starts))):
        start = seg_starts[s_idx]
        end = min(start + seg_size, n)  # this segment covers layers [start, end)

        seg_acts = [checkpoints[start]]
        for j in range(start, end - 1):  # recompute interior activations
            aj = model.layers[j].forward(seg_acts[-1])
            meter.alloc(aj)
            seg_acts.append(aj)
        out_act = a if end == n else checkpoints[end]
        seg_acts.append(out_act)

        for j in reversed(range(start, end)):
            grad = model.layers[j].backward(
                seg_acts[j - start], seg_acts[j - start + 1], grad
            )

        for aj in seg_acts[1:-1]:  # free recomputed interiors
            meter.free(aj)
        meter.free(out_act)  # segment output: a checkpoint, or the model output
        # seg_acts[0] is this segment's input checkpoint; it is freed when
        # the *previous* segment treats it as out_act (or it is x, unmetered).
    return loss
