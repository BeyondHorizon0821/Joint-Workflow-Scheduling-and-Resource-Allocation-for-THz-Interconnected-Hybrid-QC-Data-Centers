"""On-policy PPO with a single scalar value, joint action ratio and system reward."""

import math

import numpy as np
import torch

from .env import BatchedEnv
from .inputs import features


class RolloutPolicy:
    """Reuse the static-shape inference graph for environment interaction."""

    def __init__(self, actor, batch, device, greedy=False):
        self.actor = actor
        self.greedy = greedy
        self.input = torch.zeros(batch, 4, 24, device=device)
        self.graph = None
        if self.input.is_cuda:
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.forward()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.outputs = self.forward()

    @torch.no_grad()
    def forward(self):
        return self.actor(self.input, greedy=self.greedy)

    def act(self, obs):
        self.input.copy_(torch.from_numpy(obs))
        if self.graph:
            self.graph.replay()
            actions, raw, logp = self.outputs
        else:
            actions, raw, logp = self.forward()
        a = actions.cpu().numpy()
        return (a[:, :4], a[:, 4:8], a[:, 8:]), raw, logp


def collect(env, policy, length):
    shape = (length, env.n_envs)
    device = policy.input.device
    obs = np.empty((length + 1, env.n_envs, 4, 24), np.float32)
    rewards = np.empty(shape, np.float64)
    done = np.empty(shape, np.float32)
    actions = torch.empty((*shape, 12), device=device)
    old = torch.empty(shape, device=device)
    for t in range(length):
        obs[t] = env.observe()
        a, raw, logp = policy.act(obs[t])
        actions[t].copy_(raw)
        old[t].copy_(logp)
        rewards[t], done[t] = env.step(*a)
    obs[-1] = env.observe()
    assert not done[:-1].any() and (done[-1] == float(env.t == env.steps)).all()
    return (
        torch.as_tensor(obs, device=device),
        actions,
        old,
        torch.as_tensor(rewards, device=device, dtype=torch.float32),
        torch.as_tensor(done, device=device),
    )


@torch.no_grad()
def gae(rewards, done, values, gamma, lam):
    if (
        rewards.ndim != 2
        or done.shape != rewards.shape
        or values.shape != (len(rewards) + 1, rewards.size(1))
    ):
        raise ValueError("Expected a scalar reward, done and value for every system")
    continuation = (1 - done) * gamma
    delta = rewards + continuation * values[1:] - values[:-1]
    advantages = torch.empty_like(delta)
    last = torch.zeros_like(rewards[0])
    for t in reversed(range(len(delta))):
        last = delta[t] + continuation[t] * lam * last
        advantages[t] = last
    return advantages, values[:-1] + advantages


def update(actor, value, opts, batch, fraction, args):
    states, actions, old, rewards, done = batch
    with torch.no_grad():
        values = value(states) * args.value_scale
        advantage, target = gae(rewards, done, values, args.gamma, args.lam)
    x = states[:-1].flatten(0, 1)
    target = target.flatten() / args.value_scale
    critic_opt, actor_opt = opts
    for _ in range(args.value_epochs):
        for idx in torch.randperm(len(x), device=x.device).split(args.minibatch):
            loss_v = (value(x[idx]) - target[idx]).square().mean()
            critic_opt.zero_grad(set_to_none=True)
            loss_v.backward()
            torch.nn.utils.clip_grad_norm_(value.parameters(), 1)
            critic_opt.step()
    # Only omit slots in which all available actions are forced. No local rewards.
    stage = x[..., 0]
    valid = (((stage == 2) | (stage == 4)).sum(-1) > 1) | (stage == 6).any(-1)
    x = x[valid]
    a = actions.flatten(0, 1)[valid]
    old = old.flatten()[valid]
    adv = advantage.flatten()[valid]
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
    stats = []
    for _ in range(args.epochs):
        for idx in torch.randperm(len(x), device=x.device).split(args.minibatch):
            if len(idx) < 64 and len(x) >= 64:
                continue
            lp, ent = actor(x[idx], recorded=a[idx])
            log_ratio = lp - old[idx]
            ratio = log_ratio.exp()
            clipped = ratio.clamp(1 - args.clip, 1 + args.clip)
            surrogate = torch.minimum(adv[idx] * ratio, adv[idx] * clipped)
            loss = -surrogate.mean() - args.entropy * max(0.05, 1 - fraction) * ent.mean()
            actor_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.8)
            actor_opt.step()
            with torch.no_grad():
                stats.append(
                    torch.stack(
                        [
                            ent.mean(),
                            (ratio - 1 - log_ratio).mean(),
                            ((ratio - 1).abs() > args.clip).float().mean(),
                        ]
                    )
                )
    entropy, kl, clipfrac = torch.stack(stats).mean(0).tolist()
    return dict(
        entropy=entropy,
        kl=kl,
        clipfrac=clipfrac,
        value_mse=float(loss_v.detach()),
        samples=len(x),
        mean_slot_reward=float(rewards.mean()),
        terminals=int(done.sum()),
    )


@torch.no_grad()
def validation(env, policy, seed):
    env.reset(seed)
    result = np.zeros(env.n_envs, np.float64)
    for _ in range(env.steps):
        actions = policy.act(env.observe())[0]
        result += env.step(*actions)[0]
    return dict(mean=float(result.mean()), se=float(result.std() / math.sqrt(len(result))))


@torch.no_grad()
def fit_scaler(actor, value, cfg, args):
    # Estimate column-wise moments using one random-policy rollout.
    # These samples are discarded. No rewards or actions enter the transform.
    warm = BatchedEnv(cfg, args.envs, args.seed * 100000 + 90000)
    raw = collect(warm, RolloutPolicy(actor, args.envs, args.device), args.length)[0][:-1]
    std, mean = torch.std_mean(features(raw), dim=(0, 1, 2), unbiased=False)
    scale = 1 / std.clamp_min(0.01)

    def normalize(module, inputs):
        return ((inputs[0] - mean) * scale,)

    for first in (actor.comm[0], actor.shots[0], value.encoder[0]):
        first.register_forward_pre_hook(normalize)
    return mean, scale


@torch.no_grad()
def export(actor, deployed, mean, scale):
    # Fold the fixed affine transform into the two first linear layers.
    # Validate exactly the exported weights used in the native simulator.
    deployed.load_state_dict(actor.state_dict())
    for first in (deployed.comm[0], deployed.shots[0]):
        first.weight.mul_(scale)
        first.bias.sub_(first.weight @ mean)
