"""Frozen simulator defaults shared by evaluation and PPO training."""

from thz_qpu_sim.config import SystemConfig


def make_config(**overrides) -> SystemConfig:
    """Create a fresh, validated matched-template configuration."""
    return SystemConfig(**overrides)
