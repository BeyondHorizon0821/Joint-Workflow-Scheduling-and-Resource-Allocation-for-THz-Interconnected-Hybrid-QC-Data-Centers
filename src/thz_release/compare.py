"""Evaluate paired PPO snapshots on the original CPU simulator.

Run from a repository checkout. Batch sizes are fixed to preserve the original
matrix shapes. Full results are written as portable episode rows and summaries.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from thz_qpu_sim.action import SchedulerAction
from thz_qpu_sim.env import MultiQPUEnv
from thz_qpu_sim.policies import SpreadReferenceStopPolicy
from thz_qpu_sim.workflow import Stage

from .config import make_config
from .paths import CONFIG, RESULTS, WEIGHTS
from .ppo import load_actor

PROTOCOL = json.loads((CONFIG.parent / "ppo.json").read_text())
STAGES = {stage.value: i for i, stage in enumerate(Stage)}
METRICS = (
    "total_reward",
    "mean_round_latency_s",
    "mean_return_latency_s",
    "terminated_workflows",
    "max_round_forced_terminations",
    "open_workflows_completed",
    "round_deadline_violation_rate",
    "return_deadline_violation_rate",
    "mean_completed_loop_shots",
)
COLUMNS = ("set", "policy", "seed", *METRICS)


def encode(obs):
    x = np.empty((4, 24), dtype=np.float32)
    x[:, 19] = obs["blockage"]
    x[:, 20:] = obs["snr_db"]
    for i, q in enumerate(obs["qpu_states"]):
        x[i, :19] = (
            STAGES[q["stage"]],
            q["workflow_type"] == "l",
            q["kmax"],
            q["current_round_idx"],
            q["u_eff"],
            q["stop_threshold"],
            q["q_f_bits"],
            q["q_r_bits"],
            q["l_pre"],
            q["l_q"],
            q["l_post"],
            q["n_meas"],
            q["reference_shots"],
            q["quantum_fidelity"],
            q["return_deadline_slots"],
            q["round_deadline_slots"],
            round(q["elapsed_return_s"] / 0.001),
            round(q["elapsed_round_s"] / 0.001),
            q["reference_qexec_slots"],
        )
    return x


def decode(obs, owners, powers, shots):
    action = SchedulerAction.empty(4, 4)
    states = obs["qpu_states"]
    for band, owner in enumerate(owners):
        if owner == -1:
            continue
        if not 0 <= owner < 4:
            raise ValueError("Invalid band owner")
        stage = states[owner]["stage"]
        if stage == Stage.FWD_TX.value:
            action.x_f[owner, band] = 1
        elif stage == Stage.RET_TX.value:
            action.x_r[owner, band] = 1
        else:
            raise ValueError("Only waiting transmitters may receive bands")
    action.power_share_f[:] = powers
    action.power_share_r[:] = powers
    for i, q in enumerate(states):
        if q["stage"] == Stage.DECISION.value:
            action.u_stop[i] = 0
            action.shots_idx[i] = shots[i]
    return action


@lru_cache(maxsize=5)
def get_model(name, path):
    if (
        name != "custom"
        and hashlib.sha256(path.read_bytes()).hexdigest() != PROTOCOL["weights"][name]
    ):
        raise ValueError(f"Unexpected checkpoint contents in {path}")
    return load_actor(path)


@torch.inference_mode()
def batch(job):
    split, policy, path, seeds = job
    cfg = make_config(steps=PROTOCOL["steps"])
    envs = [MultiQPUEnv(replace(cfg, seed=seed)) for seed in seeds]
    if policy == "spread":
        for e, seed in zip(envs, seeds):
            e.run(SpreadReferenceStopPolicy(e.cfg, seed=seed + 1000))
    else:
        model = get_model(policy, path)
        for _ in range(cfg.steps):
            obs = [e.observe() for e in envs]
            x = torch.as_tensor(np.stack([encode(o) for o in obs]))
            owners, powers, shots = (t.numpy() for t in model.predict(x))
            if not np.isfinite(powers).all() or (powers < 0).any():
                raise ArithmeticError("Invalid power share")
            for i, e in enumerate(envs):
                e.step(decode(obs[i], owners[i], powers[i], shots[i]), include_summary=False)
    rows = []
    for seed, e in zip(seeds, envs):
        metrics = e.metrics.summary()
        rows.append((split, policy, seed, *(metrics[k] for k in METRICS)))
    return rows


def summarize(path, out):
    groups = defaultdict(lambda: defaultdict(dict))
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            seed = int(row["seed"])
            values = groups[row["set"]][row["policy"]]
            if seed in values:
                raise ValueError(f"Duplicate episode for seed {seed}")
            values[seed] = np.array([float(row[k]) for k in METRICS])
    if not groups:
        raise ValueError("No episodes")
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "set",
                "policy",
                "episodes",
                "mean_reward",
                "gain_pct",
                "gain_ci95_low",
                "gain_ci95_high",
                "completed",
                "round_ms",
                "return_ms",
            ]
        )
        for split, policies in groups.items():
            seeds = sorted(policies["spread"])
            ref = np.array([policies["spread"][seed][0] for seed in seeds])
            if not seeds or ref.mean() == 0:
                raise ValueError("A nonzero paired Spread reference is required")
            for name, values in policies.items():
                if sorted(values) != seeds:
                    raise ValueError("Policy and Spread seeds must match")
                data = np.stack([values[s] for s in seeds])
                scores = data[:, 0]
                gain = 100 * (scores.mean() / ref.mean() - 1)
                rng = np.random.default_rng(92801)
                samples = []
                for _ in range(40):
                    ix = rng.integers(len(seeds), size=(250, len(seeds)))
                    denominator = ref[ix].mean(axis=1)
                    if np.any(denominator == 0):
                        raise ValueError("Insufficient episodes for a ratio interval")
                    samples.extend(100 * (scores[ix].mean(axis=1) / denominator - 1))
                lo, hi = np.quantile(samples, [0.025, 0.975])
                means = data.mean(axis=0)
                writer.writerow(
                    [
                        split,
                        name,
                        len(data),
                        scores.mean(),
                        gain,
                        lo,
                        hi,
                        means[3] - means[4],
                        1000 * means[1],
                        1000 * means[2],
                    ]
                )
                print(f"{split:14} {name:21} {scores.mean():9.2f} {gain:+7.2f}%")


def init_worker():
    torch.set_num_threads(1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--set", choices=(*PROTOCOL["sets"], "all"), default="paper")
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--episodes", type=int, help="Run a subset of each chosen seed block")
    cli.add_argument("--out", type=Path, default=Path("runs/ppo"))
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--checkpoint", type=Path, help="Compare your own PPO checkpoint with Spread")
    mode.add_argument(
        "--summarize-only",
        action="store_true",
        help="Rebuild all statistics directly from the bundled episode CSV",
    )
    args = cli.parse_args()
    if args.out.resolve().is_relative_to(RESULTS):
        cli.error("Write new outputs outside results/")
    if args.workers < 1 or (args.episodes is not None and args.episodes < 1):
        cli.error("Use positive counts")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        summarize(RESULTS / "evaluation/episodes.csv", args.out / "summary.csv")
        return
    actors = {k: WEIGHTS / "ppo" / f"{k}.pt" for k in PROTOCOL["weights"]}
    if args.checkpoint:
        actors = {"custom": args.checkpoint}
    jobs = []
    size = PROTOCOL["batch_size"]
    for split, (start, count) in PROTOCOL["sets"].items():
        if args.set not in ("all", split):
            continue
        end = start + min(count, args.episodes or count)
        for policy, path in {"spread": None, **actors}.items():
            for s in range(start, end, size):
                jobs.append((split, policy, path, list(range(s, min(end, s + size)))))
    init_worker()
    out = args.out / "episodes.csv"
    workers = min(args.workers, len(jobs))
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        with out.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(COLUMNS)
            window = max(4 * workers, 64)
            for offset in range(0, len(jobs), window):
                for rows in pool.map(batch, jobs[offset : offset + window]):
                    writer.writerows(rows)
    summarize(out, args.out / "summary.csv")


if __name__ == "__main__":
    main()
