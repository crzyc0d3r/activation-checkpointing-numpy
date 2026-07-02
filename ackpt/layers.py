"""Minimal dense layers and an MLP container with explicit
forward/backward so we can control exactly which activations are stored."""

from __future__ import annotations

import numpy as np


class Dense:
    """Fully-connected layer, optionally followed by ReLU.

    The layer is deliberately stateless with respect to activations:
    ``backward`` receives both the input activation and the output
    activation as arguments. This is what makes it possible to feed it
    either cached activations (full mode) or recomputed activations
    (checkpointed mode) without changing any layer code.
    """

    def __init__(self, in_dim: int, out_dim: int, rng: np.random.Generator, relu: bool = True):
        limit = np.sqrt(6.0 / (in_dim + out_dim))
        self.W = rng.uniform(-limit, limit, size=(in_dim, out_dim))
        self.b = np.zeros(out_dim)
        self.relu = relu
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x: np.ndarray) -> np.ndarray:
        z = x @ self.W + self.b
        if self.relu:
            np.maximum(z, 0.0, out=z)
        return z

    def backward(self, x_in: np.ndarray, a_out: np.ndarray, grad_a: np.ndarray) -> np.ndarray:
        """Accumulate parameter grads and return the gradient w.r.t. x_in.

        For ReLU layers the mask is recovered from the *output* activation
        (a_out > 0), so no separate pre-activation needs to be stored.
        """
        grad_z = grad_a * (a_out > 0) if self.relu else grad_a
        self.dW[...] = x_in.T @ grad_z
        self.db[...] = grad_z.sum(axis=0)
        return grad_z @ self.W.T


class MLP:
    """A stack of square Dense layers (last layer is linear)."""

    def __init__(self, n_layers: int, width: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.layers = [
            Dense(width, width, rng, relu=(i < n_layers - 1))
            for i in range(n_layers)
        ]

    def zero_grads(self) -> None:
        for layer in self.layers:
            layer.dW[...] = 0.0
            layer.db[...] = 0.0

    def grads(self) -> list[np.ndarray]:
        return [g for layer in self.layers for g in (layer.dW, layer.db)]
