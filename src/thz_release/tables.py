"""Aggregate per-episode measurements into the numerical results in Section V."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from .paths import CONFIG, RESULTS

CASES = json.loads((CONFIG / "cases.json").read_text(encoding="utf-8"))
SETTINGS = json.loads((CONFIG / "environment.json").read_text(encoding="utf-8"))


def write_table(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def gain(value, base):
    return 100 * (value / base - 1) if base else float("nan")


def shot_table(episodes, out):
    counts = SETTINGS["shots_choices"]
    rows = []
    for group in [*SETTINGS["circuit_type_choices"], "all"]:
        suffix = "" if group == "all" else group + "_"
        totals = [
            sum(m.get(f"completed_loop_shots_count_{suffix}{s}", 0) for m in episodes)
            for s in counts
        ]
        n = sum(totals)
        shares = [100 * v / n if n else 0 for v in totals]
        average = sum(v * s for v, s in zip(totals, counts)) / n if n else 0
        rows.append([group, *shares, n, average / 1000])
    columns = ["task", *[f"{s}_pct" for s in counts], "rounds", "mean_thousands"]
    write_table(out / "table_IV.csv", columns, rows)


def performance(episodes):
    def mean(key):
        return fmean(m[key] for m in episodes)

    completed = mean("terminated_workflows") - mean("max_round_forced_terminations")
    return {
        "round_ms": 1000 * mean("mean_round_latency_s"),
        "return_ms": 1000 * mean("mean_return_latency_s"),
        "completed_workflows": completed,
        "target_reached": completed - mean("open_workflows_completed"),
        "round_violations_pct": 100 * mean("round_deadline_violation_rate"),
        "return_violations_pct": 100 * mean("return_deadline_violation_rate"),
    }


def parameter_counts(out):
    # Count parameters from the supplied networks, independently of reward statistics.
    from .paper import load_policy

    rows = []
    for name in ("joint", "quantum"):
        report = load_policy(name).parameter_report
        actor = report["actor_parameters"]
        quantum = report["qnn_branch_parameters"]
        rows.append(
            [
                name,
                actor - quantum,
                quantum,
                actor,
                report["critic_parameters"],
                report["total_trainable_parameters"],
            ]
        )
    write_table(
        out / "table_V.csv",
        ["policy", "classical_actor", "quantum_angles", "actor", "critic", "total"],
        rows,
    )


def curves(out):
    rows = []
    for i in range(1, 10):
        rho = i / 10
        for k in range(21):
            remaining = (rho**k - rho**20) / (1 - rho**20)
            rows.append([rho, k, remaining])
    write_table(out / "figure_6.csv", ["rho", "round", "remaining_fraction"], rows)


def summarize(path, out):
    if out.resolve().is_relative_to(RESULTS):
        raise ValueError("Write generated tables outside results/")
    out.mkdir(parents=True, exist_ok=True)
    by_suite = defaultdict(lambda: defaultdict(list))
    observed = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = (row["suite"], row["label"], row["seed"])
        if key in observed:
            raise ValueError(f"Duplicate episode {key}")
        observed.add(key)
        by_suite[row["suite"]][row["label"]].append(row["metrics"])
    if not observed:
        raise ValueError("No episodes to summarize")
    for suite, groups in by_suite.items():
        rewards = {name: fmean(m["total_reward"] for m in runs) for name, runs in groups.items()}
        cases = [c for c in CASES if c["suite"] == suite]
        if set(groups) != {case["label"] for case in cases}:
            raise ValueError(f"Incomplete set of policies for {suite}")
        if suite in ("main", "quantum"):
            file = "figure_5a.csv" if suite == "main" else "figure_5b.csv"
            rows = []
            for name, reward in sorted(rewards.items()):
                rows.append([name, len(groups[name]), reward, gain(reward, rewards["spread"])])
                print(f"{suite:10} {name:16} {reward:10.3f}")
            write_table(out / file, ["policy", "episodes", "mean_reward", "gain_pct"], rows)
        if suite == "main":
            base, joint = performance(groups["spread"]), performance(groups["joint"])
            rows = [[key, base[key], joint[key], gain(joint[key], base[key])] for key in base]
            write_table(out / "table_III.csv", ["metric", "spread", "joint", "change_pct"], rows)
            shot_table(groups["joint"], out)
        if suite in ("blockage", "rho"):
            variable = "p01" if suite == "blockage" else "utility_rho"
            values = sorted({c["config"][variable] for c in cases})
            rows = []
            for value in values:
                matched = [c for c in cases if c["config"][variable] == value]
                spread = next(rewards[c["label"]] for c in matched if c["kind"] == "spread")
                policies = [rewards[c["label"]] for c in matched if c["kind"] == "full"]
                joint = fmean(policies)
                rows.append([value, spread, joint, len(policies), gain(joint, spread)])
                print(f"{variable}={value:.2f}   {gain(joint, spread):+.2f}%")
            file = "table_VI.csv" if suite == "rho" else "figure_7.csv"
            write_table(out / file, [variable, "spread", "joint", "policy_count", "gain_pct"], rows)
    parameter_counts(out)
    curves(out)
    print(f"Results written to {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="?", default=RESULTS / "paper/episodes.jsonl")
    parser.add_argument("--out", type=Path, default=Path("runs/tables"))
    args = parser.parse_args()
    summarize(args.episodes, args.out)
