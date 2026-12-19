"""Classical actor for the scalar-return PPO experiment."""

from pathlib import Path

import torch
from torch import nn

from .inputs import FEATURES, features


def mlp(dim, width, out, gain=0.1):
    net = nn.Sequential(
        nn.Linear(dim, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, out)
    )
    for layer in [net[0], net[2], net[4]]:
        nn.init.orthogonal_(layer.weight, gain if layer is net[4] else 1.5)
        nn.init.zeros_(layer.bias)
    return net


def categorical(logits, greedy, recorded):
    if recorded is not None:
        choice = recorded.long()
    elif greedy:
        choice = logits.argmax(-1)
    else:
        choice = (logits - torch.empty_like(logits).exponential_().log()).argmax(-1)
    logs = logits.log_softmax(-1)
    return choice, logs.gather(-1, choice.unsqueeze(-1)).squeeze(-1), -(logs.exp() * logs).sum(-1)


class PPOActor(nn.Module):
    """No candidate scores, outcome estimates, expert features or fixed action preferences."""

    def __init__(self, size=96, std=0.45):
        super().__init__()
        self.size = size
        self.std = std
        # A categorical logit for every (band, previous count) and one independent
        # power parameter. Both categorical and continuous choices are learned.
        self.comm = mlp(FEATURES, size, 17)
        self.shots = mlp(FEATURES, size, 7)

    def forward(self, x, greedy=False, recorded=None):
        active = (x[..., 0] == 2) | (x[..., 0] == 4)
        valid = active.any(-1)
        decision = x[..., 0] == 6
        ins = features(x)
        out = self.comm(ins)
        scores = out[..., :16].reshape(-1, 4, 4, 4)
        count = torch.zeros_like(active, dtype=torch.long)
        owners = []
        lp = torch.zeros_like(out[:, 0, 0])
        entropy = torch.zeros_like(lp)
        for band in range(4):
            logits = scores[:, :, band].gather(-1, count.unsqueeze(-1)).squeeze(-1)
            logits = logits.masked_fill(~active, -1e8)
            choice, logp, ent = categorical(
                logits, greedy, None if recorded is None else recorded[:, band]
            )
            owners.append(choice)
            count = count.scatter_add(1, choice[:, None], torch.ones_like(choice[:, None]))
            lp = lp + logp
            entropy = entropy + ent
        lp = lp * valid
        entropy = entropy * valid
        served = (count > 0) & active
        fwd = served & (x[..., 0] == 2)
        ret = served & (x[..., 0] == 4)
        shared = (fwd & (fwd.sum(-1, keepdim=True) > 1)) | (ret & (ret.sum(-1, keepdim=True) > 1))
        mu = out[..., 16]
        if recorded is not None:
            latent = recorded[:, 4:8]
        elif greedy:
            latent = mu
        else:
            latent = mu + self.std * torch.randn_like(mu)
        # Fixed variance. The Gaussian normalization cancels in the likelihood ratio.
        lp = lp - 0.5 * ((((latent - mu) / self.std).square()) * shared).sum(-1)
        shots, logp, ent = categorical(
            self.shots(ins), greedy, None if recorded is None else recorded[:, 8:]
        )
        lp = lp + (logp * decision).sum(-1)
        entropy = entropy + (ent * decision).sum(-1)
        if recorded is not None:
            return lp, entropy
        bands = torch.stack(owners, -1)
        raw = torch.cat((bands, latent, shots), -1)
        powers = torch.exp(latent.clamp(-40, 40)) * served
        actions = torch.cat((bands.masked_fill(~valid[:, None], -1), powers, shots), -1)
        return actions, raw, lp

    @torch.inference_mode()
    def predict(self, x):
        actions, _, _ = self(x, greedy=True)
        return actions[:, :4].int(), actions[:, 4:8], actions[:, 8:].int()


class ScalarCritic(nn.Module):
    """One value for the entire four-QPU system."""

    def __init__(self, size=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(FEATURES, size), nn.SiLU(), nn.Linear(size, size), nn.SiLU()
        )
        self.head = mlp(size, size, 1, 1.0)

    def forward(self, x):
        return self.head(self.encoder(features(x)).mean(-2)).squeeze(-1)


def load_actor(path, device="cpu"):
    """Load a tensor-only actor state dict with the fitted input transform folded in."""
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(
        isinstance(item, torch.Tensor) for item in state.values()
    ):
        raise ValueError("Expected a PPO actor state dict")
    model = PPOActor(size=state["comm.0.weight"].shape[0])
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
