"""Plot validation measurements for the two PPO schedules."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


def load_curves(directory):
    info = json.loads((directory / "checkpoints.json").read_text(encoding="utf-8"))
    spread = info["validation_spread"]["mean"]
    runs = info["training_runs"]
    interval = info["common"]["valid_every"]
    steps = np.arange(interval, info["common"]["updates"] + 1, interval)
    scores = {(run["schedule"], run["seed"]): {} for run in runs}
    with (directory / "validation.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["schedule"], int(row["seed"])
            step = int(row["update"])
            if step in scores[key]:
                raise ValueError(f"Duplicate measurement for {key}, update {step}")
            scores[key][step] = 100 * (float(row["mean_reward"]) / spread - 1)
    curves = {}
    for schedule in ("fixed-tail", "extended-decay"):
        curves[schedule] = np.asarray(
            [[scores[schedule, seed][u] for u in steps] for seed in (27401, 27402, 27403)]
        )
    return steps, curves, spread


def plot(directory, output):
    steps, curves, spread = load_curves(directory)
    ink, muted = "#172f49", "#4b647a"
    teal, orange = "#006f6a", "#ba531d"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.72, bottom=0.22, wspace=0.085)
    fig.text(0.075, 0.91, "PPO validation reward", weight="bold", fontsize=18, color=ink)
    fig.text(
        0.075,
        0.845,
        f"256 fixed validation episodes     /     Spread mean {spread:,.2f}     /     "
        "Evaluated every 60 updates",
        fontsize=10.8,
        color=muted,
    )
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce4ea", lw=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b7c7d2")
        ax.tick_params(length=0, pad=7, colors=muted)
        ax.set_xlim(0, 5550)
        ax.set_ylim(7, 22)
        ax.set_xticks([0, 900, 1800, 2700, 3600, 4500, 5400])
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_yticks(np.arange(8, 23, 2))
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_xlabel("PPO updates", color=ink, labelpad=8)
        for update in (1800, 3600, 5400):
            ax.axvline(update, ls="--", lw=0.8, color="#a0b0c1", zorder=1)
    main, group = axes
    main.set_ylabel("Reward gain over Spread", color=ink, labelpad=8)
    main.set_title("Fixed tail, seed 27401", loc="left", color=ink, weight="bold", pad=12)
    group.set_title(
        "Means across three training seeds", loc="left", color=ink, weight="bold", pad=12
    )
    data = curves["fixed-tail"][0]
    main.plot(steps, data, lw=1.65, color=teal)
    keep = np.isin(steps, [1800, 3600, 5400])
    main.scatter(steps[keep], data[keep], color=teal, edgecolor="white", s=62, zorder=4)
    for key, color, label in (
        ("fixed-tail", teal, "Fixed tail"),
        ("extended-decay", orange, "Extended decay"),
    ):
        values = curves[key]
        group.fill_between(steps, values.min(0), values.max(0), alpha=0.12, color=color, lw=0)
        group.plot(steps, values.mean(0), color=color, lw=1.85, label=label)
    group.legend(loc="lower right", frameon=False, fontsize=10, labelcolor=ink)
    fig.text(
        0.075,
        0.044,
        "Dots mark the three fixed checkpoints. Shading spans the "
        "three training seeds. Curves begin at update 60 and use no smoothing.",
        color=muted,
        fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("results/ppo"))
    parser.add_argument("--out", type=Path, default=Path("runs/plots/validation.png"))
    args = parser.parse_args()
    plot(args.directory, args.out)
