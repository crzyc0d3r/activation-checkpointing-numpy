"""Activation checkpointing demo package: a pure-numpy MLP with two
training modes (full activation caching vs. segment-wise checkpointing)
and an activation-memory meter to measure the tradeoff."""

from .layers import Dense, MLP
from .memory import ActivationMeter
from .train import train_step_full, train_step_checkpointed

__all__ = [
    "Dense",
    "MLP",
    "ActivationMeter",
    "train_step_full",
    "train_step_checkpointed",
]
