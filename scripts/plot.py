"""Draw the two result charts from results/*.json: uv run scripts/plot.py"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RESULTS = Path("results")

plt.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.solid_capstyle": "round",
    }
)


def new_chart(title: str, subtitle: str):
    figure, axes = plt.subplots(figsize=(8, 4.6), dpi=160, facecolor=SURFACE)
    figure.subplots_adjust(left=0.09, right=0.96, top=0.79, bottom=0.13)
    figure.text(0.09, 0.93, title, fontsize=14, fontweight="bold")
    figure.text(0.09, 0.875, subtitle, color=MUTED)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.grid(axis="y", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    axes.tick_params(length=0)
    axes.set_ylim(0, 1)
    axes.set_ylabel("Score (1 = perfect tracking)")
    return figure, axes


def add_legend(axes) -> None:
    axes.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=3, frameon=False)


def final_score(record: dict) -> float:
    return record["scores"][-1]["return"]


def plot_methods(records: list[dict]) -> None:
    figure, axes = new_chart(
        "Learning to balance and follow the target",
        "Average of 3 runs, shading shows the best and worst run",
    )
    for label, color in (("SuperMimic", BLUE), ("PPO", ORANGE), ("Exact physics", AQUA)):
        runs = [r["scores"] for r in records if r["label"] == label]
        steps = np.mean([[s["sim_steps"] / 1000 for s in run] for run in runs], axis=0)
        scores = np.array([[s["return"] for s in run] for run in runs])
        axes.fill_between(steps, scores.min(0), scores.max(0), color=color, alpha=0.1, lw=0)
        axes.plot(steps, scores.mean(0), color=color, linewidth=2, label=label)
    axes.set_xlim(0, None)
    axes.set_xlabel("Simulator steps used (thousands)")
    add_legend(axes)
    figure.savefig(RESULTS / "methods.png")


def plot_horizons(records: list[dict]) -> None:
    figure, axes = new_chart(
        "A critic lets the policy learn from shorter imagined rollouts",
        "Final score by steps imagined; dots are single runs, lines are averages",
    )
    horizons = [8, 16, 32, 64]
    for use_critic, label, color, shift in (
        (True, "With critic", BLUE, -0.04),
        (False, "Without critic", ORANGE, 0.04),
    ):
        runs = [r for r in records if r.get("use_critic", True) == use_critic]
        scores = [[final_score(r) for r in runs if r.get("horizon", 32) == h] for h in horizons]
        x = np.arange(len(horizons)) + shift
        axes.plot(x, [np.mean(s) for s in scores], color=color, linewidth=2, label=label)
        for position, values in zip(x, scores, strict=True):
            axes.scatter(
                [position] * len(values), values, s=52, color=color,
                edgecolor=SURFACE, linewidth=1.5, zorder=3,
            )  # fmt: skip
    axes.set_xticks(range(len(horizons)), [str(h) for h in horizons])
    axes.set_xlabel("Steps imagined per rollout (50 steps = 1 second)")
    add_legend(axes)
    figure.savefig(RESULTS / "horizons.png")


if __name__ == "__main__":
    methods = json.loads((RESULTS / "methods.json").read_text())
    horizons = json.loads((RESULTS / "horizons.json").read_text())
    plot_methods(methods)
    plot_horizons(horizons + [r for r in methods if r["label"] == "SuperMimic"])
