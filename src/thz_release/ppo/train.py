"""Reproduce the PPO trajectory in the four-QPU simulation."""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

from thz_release.config import make_config

from .algorithm import RolloutPolicy, collect, export, fit_scaler, update, validation
from .env import BatchedEnv
from .model import PPOActor, ScalarCritic


def guard_training(out):
    """Guard CLI training against reading saved weights and offline samples."""
    destination = out.resolve()
    opened = set()

    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.fsdecode(args[0]))
        if path.suffix not in {
            ".pt",
            ".pth",
            ".npz",
            ".npy",
            ".ckpt",
            ".onnx",
            ".safetensors",
            ".json",
            ".csv",
            ".jsonl",
        }:
            return
        if path.resolve().is_relative_to(destination):
            return
        if path.suffix in {".pt", ".pth", ".npy", ".npz", ".safetensors", ".ckpt", ".onnx"}:
            raise RuntimeError(f"Saved models and offline training data are disabled: {path.name}")
        opened.add(path.name)

    sys.addaudithook(audit)
    return opened


def save(actor, directory, name):
    """Write only CPU tensors for deterministic deployment."""
    tmp = directory / "writing.pt"
    torch.save({key: value.detach().cpu() for key, value in actor.state_dict().items()}, tmp)
    tmp.replace(directory / name)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="A new run directory")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=27401)
    parser.add_argument(
        "--schedule",
        choices=("fixed-tail", "extended-decay"),
        default="fixed-tail",
        help="Hold rates at their final values after 1,800 updates or decay over 5,400",
    )
    parser.add_argument(
        "--updates",
        type=int,
        default=5400,
        help="Stop after this many updates without rescaling either schedule",
    )
    parser.add_argument("--envs", type=int, default=512)
    parser.add_argument("--valid-envs", type=int, default=256)
    parser.add_argument("--valid-every", type=int, default=60)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("Choose a nonnegative 32-bit seed")
    if not 1 <= args.updates <= 5400 or min(args.envs, args.valid_envs, args.valid_every) <= 0:
        parser.error("Use 1 to 5,400 updates and positive batch sizes and validation periods")

    # Fixed protocol. Smaller --updates values reproduce prefixes of the trajectory.
    args.length = 100
    args.minibatch = 4096
    args.epochs = args.value_epochs = 4
    args.size = 96
    args.critic_size = 128
    args.lr = 0.0012
    args.critic_lr = 0.002
    args.gamma = 0.997
    args.lam = 0.96
    args.entropy = 0.012
    args.clip = 0.2
    args.std = 0.45
    args.value_scale = 150.0
    args.base_steps = 1800
    args.horizon = 1800 if args.schedule == "fixed-tail" else 5400
    args.validation_seed = 430000000
    if args.seed in (27401, 27402, 27403):
        args.tail_seed = 3200000000 + (args.seed - 27401) * 1000000
    else:
        args.tail_seed = 5000000000 + args.seed * 1000000
    return args


def main():
    args = options()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    args.out.mkdir(exist_ok=False, parents=True)
    opened = guard_training(args.out)
    cfg = make_config()
    if cfg.steps != 1000:
        raise ValueError("The training protocol requires 1000 slots per episode")
    (args.out / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2))
    folder = Path(__file__).parent
    manifest = dict(
        torch_version=str(torch.__version__),
        sources={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in folder.iterdir()
            if f.suffix in {".py", ".cpp"}
        },
    )
    actor = PPOActor(args.size, args.std).to(args.device)
    value = ScalarCritic(args.critic_size).to(args.device)
    mean, scale = fit_scaler(actor, value, cfg, args)
    manifest.update(mean=mean.tolist(), scale=scale.tolist(), scaler_slots=args.length * args.envs)
    deployed = PPOActor(args.size, args.std).to(args.device).eval()
    export(actor, deployed, mean, scale)
    opts = (
        torch.optim.Adam(value.parameters(), lr=args.critic_lr),
        torch.optim.Adam(actor.parameters(), lr=args.lr),
    )
    train = BatchedEnv(cfg, args.envs, args.seed * 100000)
    valid = BatchedEnv(cfg, args.valid_envs, args.validation_seed)
    sampler = RolloutPolicy(actor, args.envs, args.device)
    greedy = RolloutPolicy(deployed, args.valid_envs, args.device, greedy=True)
    best = -math.inf
    start = time.perf_counter()
    before = validation(valid, greedy, args.validation_seed)
    save(deployed, args.out, "initial.pt")
    manifest["initial_validation"] = before
    print("Initial validation", before, flush=True)
    for step in range(1, args.updates + 1):
        if train.t == train.steps:
            # Keep training streams disjoint across the three published seeds.
            # Both schedules see the same sequence of training episode seeds.
            train.reset(args.tail_seed if step == args.base_steps + 1 else None)
        batch = collect(train, sampler, args.length)
        fraction = min(1.0, step / args.horizon)
        opts[1].param_groups[0]["lr"] = args.lr * (1 - 0.85 * fraction)
        opts[0].param_groups[0]["lr"] = args.critic_lr * (1 - 0.65 * fraction)
        info = update(actor, value, opts, batch, fraction, args)
        info.update(
            update=step,
            slots=step * args.length * args.envs,
            seconds=round(time.perf_counter() - start, 2),
        )
        if step % args.valid_every == 0 or step == args.updates:
            export(actor, deployed, mean, scale)
            score = info["validation"] = validation(valid, greedy, args.validation_seed)
            save(deployed, args.out, f"step{step:04d}.pt")
            if score["mean"] > best:
                best = score["mean"]
                manifest["best_update"] = step
                save(deployed, args.out, "best.pt")
            manifest["elapsed_seconds"] = round(time.perf_counter() - start, 2)
            manifest.update(
                data_files=sorted(opened),
                steps=step,
                best_validation=best,
                adam_steps=[int(next(iter(opt.state.values()))["step"]) for opt in opts],
            )
            (args.out / "audit.json").write_text(json.dumps(manifest, indent=2))
        with (args.out / "learning.jsonl").open("a") as stream:
            stream.write(json.dumps(info, allow_nan=False) + "\n")
        if step == 1 or "validation" in info:
            print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
