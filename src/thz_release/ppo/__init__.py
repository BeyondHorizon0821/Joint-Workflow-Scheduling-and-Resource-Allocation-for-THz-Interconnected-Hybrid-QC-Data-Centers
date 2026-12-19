"""Classical policy for the joint scalar-reward PPO experiment."""

from .model import PPOActor, load_actor

__all__ = ["PPOActor", "load_actor"]
