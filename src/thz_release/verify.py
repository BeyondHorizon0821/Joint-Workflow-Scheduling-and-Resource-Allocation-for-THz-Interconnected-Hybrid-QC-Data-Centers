"""Check the bundled data and optionally compare full evaluation reruns."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .paths import CONFIG, RESULTS, ROOT, WEIGHTS

PAPER = RESULTS / "paper"
PPO = RESULTS / "evaluation"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_manifest():
    paths = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        wanted, name = line.split("  ", 1)
        path = ROOT / name
        if name in paths or not path.is_file() or digest(path) != wanted:
            raise ValueError(f"Missing, duplicate or changed release file: {name}")
        paths.add(name)
    paper = json.loads((CONFIG / "models.json").read_text())
    ppo = json.loads((CONFIG.parent / "ppo.json").read_text())
    hashes = {(WEIGHTS / "paper" / f"{name}.pt"): data["sha256"] for name, data in paper.items()}
    hashes.update({WEIGHTS / "ppo" / f"{name}.pt": h for name, h in ppo["weights"].items()})
    if set(hashes) != set(WEIGHTS.glob("*/*.pt")):
        raise ValueError("Weight inventory differs from the two manifests")
    for path, expected in hashes.items():
        if digest(path) != expected:
            raise ValueError(f"Weight mismatch in {path.name}")
    print(f"Verified {len(paths)} data files, including {len(hashes)} checkpoints")


def check_results():
    cases = json.loads((CONFIG / "cases.json").read_text())
    paper = {
        (c["suite"], c["label"], seed, c["config"]["steps"])
        for c in cases
        for seed in range(c["seed"], c["seed"] + c["episodes"])
    }
    for line in (PAPER / "episodes.jsonl").read_text().splitlines():
        row = json.loads(line)
        paper.remove((row["suite"], row["label"], row["seed"], row["steps"]))
    if paper:
        raise ValueError(f"Missing {len(paper)} paper episodes")
    protocol = json.loads((CONFIG.parent / "ppo.json").read_text())
    ppo = {
        (split, name, seed)
        for split, (start, n) in protocol["sets"].items()
        for name in ("spread", *protocol["weights"])
        for seed in range(start, start + n)
    }
    with (PPO / "episodes.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            ppo.remove((row["set"], row["policy"], int(row["seed"])))
    if ppo:
        raise ValueError(f"Missing {len(ppo)} ppo evaluation episodes")
    print("All episode identifiers match the configured policy and seed combinations")


def compare_run(reference, directory):
    for path in sorted(reference.iterdir()):
        if path.suffix not in (".csv", ".jsonl"):
            continue
        rerun = directory / path.name
        if not rerun.is_file() or digest(path) != digest(rerun):
            raise ValueError(
                f"Exact check failed for {rerun}. Use a full run with the tested stack."
            )
        print(f"Matched {path.name}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--paper-run", type=Path, help="Directory produced by paper --suite all")
    cli.add_argument("--ppo-run", type=Path, help="Directory produced by compare --set all")
    args = cli.parse_args()
    check_manifest()
    check_results()
    if args.paper_run:
        compare_run(PAPER, args.paper_run)
    if args.ppo_run:
        compare_run(PPO, args.ppo_run)


if __name__ == "__main__":
    main()
