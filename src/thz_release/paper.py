"""Run the paper's fixed-policy experiments on a CPU, without training."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from pathlib import Path

import torch

from thz_qpu_sim.config import SystemConfig
from thz_qpu_sim.env import MultiQPUEnv
from thz_qpu_sim.policies import SpreadReferenceStopPolicy

from .paper_models import load_policy as load_network
from .paths import CONFIG, WEIGHTS


def read_config(name):
    return json.loads((CONFIG / f"{name}.json").read_text(encoding="utf-8"))


CASES = read_config("cases")
ENVIRONMENT = read_config("environment")
MODELS = read_config("models")


def setup_worker():
    torch.set_num_threads(1)


@lru_cache(maxsize=6)
def load_policy(name):
    entry = MODELS[name]
    path = WEIGHTS / "paper" / f"{name}.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Weight checksum mismatch: {path.name}")
    return load_network(path, SystemConfig(**ENVIRONMENT))


class SchedulingPolicy:
    """Use the policy branches specified by the paper's four comparisons."""

    def __init__(self, case, cfg):
        self.kind = case["kind"]
        self.spread = SpreadReferenceStopPolicy(cfg, seed=cfg.seed + 1000)
        if self.kind != "spread":
            self.agent = load_policy(case["weights"])
            self.agent.cfg = cfg

    def act(self, obs):
        if self.kind == "spread":
            return self.spread.act(obs)
        action = self.agent.act(obs)
        if self.kind == "comm":
            for i, qpu in enumerate(obs["qpu_states"]):
                if qpu["stage"] == "Decision":
                    action.u_stop[i] = 0
                    action.shots_idx[i] = self.spread._reference_shots_idx(qpu)
                else:
                    action.u_stop[i] = -1
                    action.shots_idx[i] = -1
        elif self.kind == "shots":
            baseline = self.spread.act(obs)
            baseline.shots_idx = action.shots_idx.copy()
            baseline.u_stop = action.u_stop.copy()
            return baseline
        return action


def run_episode(job):
    case, seed, steps = job
    config = dict(ENVIRONMENT, **case["config"])
    config["seed"] = seed
    config["steps"] = steps
    cfg = SystemConfig(**config)
    env = MultiQPUEnv(cfg)
    policy = SchedulingPolicy(case, cfg)
    with torch.inference_mode():
        result = env.run(policy)
    keep = (
        "total_reward",
        "mean_round_latency_s",
        "mean_return_latency_s",
        "terminated_workflows",
        "max_round_forced_terminations",
        "open_workflows_completed",
        "round_deadline_violation_rate",
        "return_deadline_violation_rate",
    )
    metrics = {key: float(result[key]) for key in keep}
    if case["suite"] == "main" and case["label"] == "joint":
        metrics.update(
            {k: int(v) for k, v in result.items() if k.startswith("completed_loop_shots_count_")}
        )
    return dict(suite=case["suite"], label=case["label"], seed=seed, steps=steps, metrics=metrics)


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Use a positive integer.")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("all", "main", "quantum", "rho", "blockage"),
        default="main",
        help="Default: main (Fig. 5a and Tables III–IV).",
    )
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument(
        "--episodes", type=positive_int, help="Limit runs per case for a quick check."
    )
    parser.add_argument(
        "--steps", type=positive_int, help="Override the 1,000-slot horizon for a quick check."
    )
    parser.add_argument("--out", type=Path, default=Path("runs/paper"))
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(CONFIG.parents[1] / "results"):
        parser.error("Choose a run directory outside the bundled reference results")
    args.out.mkdir(exist_ok=True, parents=True)
    cases = [c for c in CASES if args.suite in ("all", c["suite"])]
    jobs = []
    for case in cases:
        count = min(args.episodes or case["episodes"], case["episodes"])
        for seed in range(case["seed"], case["seed"] + count):
            jobs.append((case, seed, args.steps or case["config"]["steps"]))
    # Overlap slow statevector episodes with classical work when using multiple processes.
    jobs.sort(key=lambda job: job[0].get("weights") != "quantum")
    setup_worker()
    print(f"Evaluating {len(jobs)} episodes on {args.workers} CPU worker(s).", flush=True)
    # Bound the number of unresolved tasks. A large backlog can saturate
    # the multiprocessing wake-up pipe, especially on Python 3.10.
    workers = min(len(jobs), args.workers)
    queue = iter(jobs)
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=setup_worker) as pool:
        pending = {
            pool.submit(run_episode, next(queue)) for _ in range(min(2 * workers, len(jobs)))
        }
        while pending:
            ready, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                rows.append(future.result())
                if len(rows) % 50 == 0 or len(rows) == len(jobs):
                    print(f"{len(rows)}/{len(jobs)} episodes", flush=True)
                job = next(queue, None)
                if job is not None:
                    pending.add(pool.submit(run_episode, job))
    rows.sort(key=lambda row: (row["suite"], row["label"], row["seed"]))
    path = args.out / "episodes.jsonl"
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    temp.replace(path)
    from .tables import summarize

    summarize(path, args.out)


if __name__ == "__main__":
    main()
