"""Package W&B charts for the completed assignment experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import wandb


def log_charts(run, trials, evaluations) -> None:
    environments = sorted({trial["environment"] for trial in trials})
    for environment in environments:
        env_trials = [trial for trial in trials if trial["environment"] == environment]
        validation = wandb.Table(
            columns=["Algorithm and variant", "Mean validation reward"],
            data=[
                [f"{row['algorithm']} / {row['variant']}", row["mean_validation_reward"]]
                for row in env_trials
            ],
        )
        run.log({
            f"{environment}/validation_reward": wandb.plot.bar(
                validation,
                "Algorithm and variant",
                "Mean validation reward",
                title=f"{environment} mean validation reward",
            )
        })

        for algorithm in sorted({trial["algorithm"] for trial in env_trials}):
            variants = [trial for trial in env_trials if trial["algorithm"] == algorithm]
            histories = [trial["episode_history"] for trial in variants]
            run.log({
                f"{environment}/{algorithm}/training_reward": wandb.plot.line_series(
                    xs=[[row["episode"] for row in history] for history in histories],
                    ys=[
                        [row["train/mean_return_last_10"] for row in history]
                        for history in histories
                    ],
                    keys=[trial["variant"] for trial in variants],
                    title=f"{environment} {algorithm} training reward (10-episode mean)",
                    xname="Training episode",
                )
            })

        tests = [result for result in evaluations if result["environment"] == environment]
        if tests:
            for metric, label in (
                ("steps", "length (steps)"),
                ("duration_seconds", "wall-clock duration (seconds)"),
            ):
                run.log({
                    f"{environment}/test_{metric}": wandb.plot.line_series(
                        xs=[[row["episode"] for row in result["episodes"]] for result in tests],
                        ys=[[row[metric] for row in result["episodes"]] for result in tests],
                        keys=[result["algorithm"] for result in tests],
                        title=f"{environment} final test episode {label}",
                        xname="Test episode",
                    )
                })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/experiments.json"))
    parser.add_argument("--project", default="assignment3-dqn-wandb")
    parser.add_argument("--entity", help="W&B username or team for an online chart run.")
    parser.add_argument("--wandb-mode", choices=("offline", "online"), default="offline")
    args = parser.parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    with wandb.init(
        project=args.project,
        entity=args.entity,
        name="assignment3-experiment-charts",
        job_type="experiment-charts",
        mode=args.wandb_mode,
        settings=wandb.Settings(
            disable_git=True,
            disable_code=True,
            allow_offline_artifacts=False,
            x_disable_meta=True,
            x_disable_stats=True,
        ),
    ) as run:
        log_charts(run, results["trials"], results["evaluations"])
        files_dir = Path(run.dir)
        run_id = run.id
        run_url = run.url

    if args.wandb_mode == "online":
        print(f"Logged W&B charts at {run_url}.")
        return

    run_dir = files_dir.parent
    archive_path = args.results.with_name("wandb-charts.zip")
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
        for path in [run_dir / f"run-{run_id}.wandb", *sorted((files_dir / "media").rglob("*"))]:
            if path.is_file():
                archive.write(path, path.relative_to(run_dir.parent))
    print(f"Packaged W&B chart run {run_id} in {archive_path}.")


if __name__ == "__main__":
    main()
