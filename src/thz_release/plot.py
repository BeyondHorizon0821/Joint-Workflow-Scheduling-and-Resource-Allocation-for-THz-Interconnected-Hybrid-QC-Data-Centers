"""Regenerate the numerical plots from the CSVs produced by summarize.py."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .paths import RESULTS


def read(directory, filename):
    with (directory / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def bars(axis, labels, values, colors, title, percent=False):
    columns = axis.bar(labels, values, color=colors, width=0.64)
    axis.bar_label(
        columns,
        labels=[f"{v:.2f}" + ("%" if percent else "") for v in values],
        padding=4,
        fontsize=9,
    )
    axis.set_title(title, pad=12, loc="left", fontsize=11, weight="bold")
    axis.set_ylim(0, max(values) * 1.16)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tables",
        type=Path,
        nargs="?",
        default=RESULTS / "paper",
        help="Directory of full-run or reference CSV files",
    )
    parser.add_argument("--out", type=Path, default=Path("runs/plots"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    )
    colors = {
        "spread": "#94A8BA",
        "communication": "#59AEAD",
        "shots": "#EAB458",
        "joint": "#20568A",
        "quantum": "#8365B6",
    }
    labels = {
        "spread": "Spread",
        "communication": "Communication\nonly",
        "shots": "Shots\nonly",
        "joint": "Joint\nactor",
        "quantum": "Quantum\nactor",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True, layout="constrained")
    for axis, panel, title, order in [
        (axes[0], "a", "(a) Classical scheduling", ["spread", "communication", "shots", "joint"]),
        (axes[1], "b", "(b) Classical and quantum actors", ["spread", "joint", "quantum"]),
    ]:
        rewards = {
            r["policy"]: float(r["mean_reward"]) for r in read(args.tables, f"figure_5{panel}.csv")
        }
        bars(
            axis,
            [labels[k] for k in order],
            [rewards[k] for k in order],
            [colors[k] for k in order],
            title,
        )
    axes[0].set_ylabel("Mean total reward")
    fig.savefig(args.out / "figure_5.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.9), layout="constrained")
    rows = read(args.tables, "figure_6.csv")
    for rho in sorted({r["rho"] for r in rows}, key=float):
        points = [r for r in rows if r["rho"] == rho]
        ax.plot(
            [int(r["round"]) for r in points],
            [float(r["remaining_fraction"]) for r in points],
            label=rho,
            color=plt.cm.viridis(0.95 - 0.9 * float(rho)),
            lw=1.7,
        )
    ax.set(
        xlabel="Completed rounds",
        ylabel="Normalized remaining reference utility",
        xticks=range(0, 21, 5),
        xlim=(0, 20),
        ylim=(0, 1.03),
    )
    ax.grid(alpha=0.2)
    ax.legend(title=r"$\rho_u$", ncol=3, frameon=False)
    fig.savefig(args.out / "figure_6.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.7, 3.7), layout="constrained")
    rows = read(args.tables, "figure_7.csv")
    bars(
        ax,
        [r["p01"] for r in rows],
        [float(r["gain_pct"]) for r in rows],
        colors["joint"],
        "Channel blockage",
        percent=True,
    )
    ax.set(xlabel=r"Blockage probability $p_{01}$", ylabel="Reward gain over Spread (%)")
    fig.savefig(args.out / "figure_7.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
