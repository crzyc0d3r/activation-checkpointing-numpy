"""A simple activation-memory meter.

Python/numpy will not literally page memory in and out for us, so instead
of trusting the allocator we *account* for activation storage explicitly:
every activation a training mode decides to keep alive is registered with
``alloc`` and released with ``free``. The meter tracks the running total
and the peak, which is exactly the quantity a framework's activation
checkpointing implementation optimizes.

Parameter and gradient memory are identical in both modes, so they are
intentionally excluded — the meter isolates the term that checkpointing
actually changes.
"""

from __future__ import annotations

import numpy as np


class ActivationMeter:
    def __init__(self) -> None:
        self.current_bytes = 0
        self.peak_bytes = 0

    def reset(self) -> None:
        self.current_bytes = 0
        self.peak_bytes = 0

    def alloc(self, arr: np.ndarray) -> None:
        self.current_bytes += arr.nbytes
        if self.current_bytes > self.peak_bytes:
            self.peak_bytes = self.current_bytes

    def free(self, arr: np.ndarray) -> None:
        self.current_bytes -= arr.nbytes

    @property
    def peak_mb(self) -> float:
        return self.peak_bytes / (1024.0 * 1024.0)
