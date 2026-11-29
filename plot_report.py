"""Render the report's figures from results/experiments.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ENVIRONMENT_LIMITS = (
    ("CartPole-v1", 500),
    ("Acrobot-v1", 500),
    ("MountainCar-v0", 200),
)
ALGORITHMS = (
    ("DQN", "#176497", "o", -0.16),
    ("DDQN", "#B55325", "D", 0.16),
)
VARIANTS = {
    "baseline": ("Baseline", "#27384D", "-"),
    "gamma_0.95": ("Discount 0.95", "#176497", "-"),
    "epsilon_decay_0.999": ("Epsilon decay 0.999", "#944E8C", "--"),
    "learning_rate_0.0005": ("Learning rate 0.0005", "#B55325", "-."),
    "replay_memory_10000": ("Replay capacity 10,000", "#28755E", "--"),
    "batch_size_32": ("Batch size 32", "#896B22", ":"),
}


def plot_test_episodes(evaluations: list[dict], output: Path) -> None:
    by_key = {
        (run["environment"], run["algorithm"]): run["episodes"]
        for run in evaluations
    }
    for environment, limit in ENVIRONMENT_LIMITS:
        if not all((environment, algorithm) in by_key for algorithm, *_ in ALGORITHMS):
            continue
        figure, (steps_axis, time_axis) = plt.subplots(
            2, 1, sharex=True, figsize=(9.5, 4.8), constrained_layout=True
        )
        figure.suptitle(
            f"{environment} final evaluation", fontweight="bold", color="#17263A"
        )
        limit_line = steps_axis.axhline(
            limit, color="#75859A", linestyle=(0, (3, 3)), linewidth=1,
            label=f"{limit}-step limit", zorder=1,
        )
        test_count = 0
        observed_steps = []
        for algorithm, color, marker, offset in ALGORITHMS:
            episodes = by_key[(environment, algorithm)]
            test_count = max(test_count, max(episode["episode"] for episode in episodes))
            positions = [episode["episode"] + offset for episode in episodes]
            steps = [episode["steps"] for episode in episodes]
            observed_steps.extend(steps)
            milliseconds = [1_000 * episode["duration_seconds"] for episode in episodes]
            for axis, values in ((steps_axis, steps), (time_axis, milliseconds)):
                axis.scatter(
                    positions, values, color=color, marker=marker, s=15,
                    linewidth=0, alpha=0.79, label=algorithm, zorder=3,
                )
        data_range = limit - min(observed_steps)
        if data_range < limit * 0.05:
            steps_axis.set_ylim(limit * 0.895, limit * 1.055)
            steps_axis.set_yticks([
                round(limit * factor) for factor in (0.9, 0.95, 1, 1.05)
            ])
        else:
            low = max(0, min(observed_steps) - data_range * 0.12)
            high = limit + data_range * 0.12
            steps_axis.set_ylim(low, high)
            grid = MaxNLocator(nbins=6, integer=True).tick_values(low, high)
            spacing = grid[1] - grid[0]
            ticks = [
                tick for tick in grid
                if low <= tick <= high and abs(tick - limit) > spacing / 2
            ]
            steps_axis.set_yticks(sorted(ticks + [limit]))
        time_axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        for axis in (steps_axis, time_axis):
            axis.grid(axis="y", color="#E5EBF0", linewidth=0.7)
            axis.set_axisbelow(True)
            axis.tick_params(length=0, pad=6)
        handles, _ = steps_axis.get_legend_handles_labels()
        steps_axis.legend(
            handles=handles[1:] + [limit_line], loc="lower center",
            ncol=3, bbox_to_anchor=(0.5, 1.01), borderaxespad=0,
        )
        steps_axis.set_ylabel("Episode length (steps)")
        time_axis.set_ylabel("Wall-clock time (ms)")
        time_axis.set_xlabel("Test episode")
        time_axis.set_xlim(0.25, test_count + 1)
        grid = MaxNLocator(nbins=10, integer=True).tick_values(1, test_count)
        time_axis.set_xticks([1, *(tick for tick in grid if 1 < tick <= test_count)])
        figure.savefig(output / f"{environment}-test-episodes.png", dpi=160)
        plt.close(figure)


def plot_training(trials: list[dict], output: Path) -> None:
    episodes = max(trial["training_episodes"] for trial in trials)
    padding = max(episodes * 0.16, 2)
    validation_edge = episodes + padding * 0.17
    validation_center = episodes + padding * 0.64
    validation_right = episodes + padding
    training_ticks = MaxNLocator(nbins=4, integer=True).tick_values(1, episodes)
    ticks = [tick for tick in training_ticks if 1 < tick <= episodes]
    ticks = [1, *ticks, validation_center]
    labels = [str(int(tick)) for tick in ticks[:-1]] + ["Val."]
    figure, axes = plt.subplots(2, 3, sharey="col", figsize=(12.0, 6.1))
    figure.subplots_adjust(left=0.085, right=0.985, bottom=0.12, top=0.80,
                           wspace=0.22, hspace=0.33)
    figure.suptitle("Training and validation returns", y=0.975, fontweight="bold", color="#17263A")

    for column, (environment, _) in enumerate(ENVIRONMENT_LIMITS):
        for row, (algorithm, *_style) in enumerate(ALGORITHMS):
            axis = axes[row, column]
            variants = [
                trial for trial in trials
                if trial["environment"] == environment and trial["algorithm"] == algorithm
            ]
            axis.set_title(f"{environment} · {algorithm}", fontsize=11, loc="left")
            axis.axvspan(validation_edge, validation_right, color="#EDF2F7", zorder=0)
            train_returns = set()
            for trial in variants:
                label, color, linestyle = VARIANTS[trial["variant"]]
                history = trial["episode_history"]
                returns = [item["train/mean_return_last_10"] for item in history]
                train_returns.update(returns)
                axis.plot(
                    [item["episode"] for item in history], returns,
                    label=label, color=color, linestyle=linestyle, linewidth=1.55, alpha=0.8,
                )
                index = list(VARIANTS).index(trial["variant"])
                offset = index - (len(VARIANTS) - 1) / 2
                validation_x = validation_center + offset * padding * 0.11
                axis.scatter(
                    validation_x, trial["mean_validation_reward"],
                    c=color, marker="D", s=21, edgecolor="white", linewidth=0.35, zorder=4,
                )
            if len(train_returns) == 1 and len(variants) > 1:
                axis.text(
                    0.03, 0.91, "Training curves overlap",
                    transform=axis.transAxes, color="#42536A", fontsize=8,
                )
            axis.set_xlim(0, validation_right)
            axis.set_xticks(ticks, labels)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.grid(axis="y", color="#E5EBF0", linewidth=0.7)
            axis.tick_params(length=0, pad=4, labelsize=8)
    legend_lines = [
        Line2D([], [], color=color, linestyle=linestyle, label=label, linewidth=1.8)
        for label, color, linestyle in VARIANTS.values()
    ]
    figure.legend(handles=legend_lines, loc="upper center", bbox_to_anchor=(0.51, 0.921),
                  ncol=6, fontsize=8)
    figure.supxlabel("Training episode · line = 10-episode mean · diamond = greedy validation mean",
                     y=0.035, fontsize=10)
    figure.supylabel("Episode return", x=0.018, fontsize=10)
    figure.savefig(output / "training-validation-returns.png", dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/experiments.json"))
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    document = json.loads(args.results.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelcolor": "#243349",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#C9D2DC",
        "xtick.color": "#42536A",
        "ytick.color": "#42536A",
        "legend.frameon": False,
        "savefig.facecolor": "white",
    })
    args.output.mkdir(parents=True, exist_ok=True)
    plot_test_episodes(document["evaluations"], args.output)
    plot_training(document["trials"], args.output)


if __name__ == "__main__":
    main()
