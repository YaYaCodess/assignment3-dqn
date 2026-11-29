"""Recover completed trials and tests from local W&B transaction logs."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import warnings
from dataclasses import fields
from pathlib import Path
from typing import Any

from dqn import AgentConfig


TRAIN_METRICS = (
    "episode",
    "train/episode_return",
    "train/episode_steps",
    "train/epsilon",
    "train/mean_loss",
    "train/mean_return_last_10",
)
TEST_METRICS = ("episode", "reward", "steps", "duration_seconds")
TEST_SUMMARY_METRICS = (
    "mean_reward",
    "std_reward",
    "mean_steps",
    "std_steps",
    "mean_duration_seconds",
    "std_duration_seconds",
)
TRIAL_METRICS = {
    "training_seconds": "training/seconds",
    "mean_training_reward": "training/mean_reward",
    "mean_validation_reward": "validation/mean_reward",
}


def _inspect_log(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "wandb", "leet", "inspect", *arguments],
        env={**os.environ, "WANDB_MODE": "offline", "WANDB_ERROR_REPORTING": "false"},
        capture_output=True,
        encoding="utf-8",
        check=False,
    )


def _read_log(path: Path) -> list[dict[str, Any]]:
    try:
        result = _inspect_log("--json", str(path.resolve()))
        detail = result.stderr.strip()
        if result.returncode:
            raise ValueError(detail or f"reader exited with {result.returncode}")
        if "incomplete .wandb file" in detail or "skipped corrupt data" in detail.lower():
            raise ValueError(detail)
        events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        if any(not isinstance(event, dict) or "type" not in event for event in events):
            raise ValueError("unexpected log record")
        return events
    except (OSError, ValueError) as exc:
        warnings.warn(f"Skipping unreadable W&B log {path}: {exc}", stacklevel=2)
        return []


def _package_versions(path: Path) -> dict[str, str]:
    requirements = path.parent / "files" / "requirements.txt"
    if not requirements.is_file():
        return {}
    versions = {}
    for line in requirements.read_text(encoding="utf-8").splitlines():
        package, _, version = line.partition("==")
        if package in ("gymnasium", "numpy", "torch", "wandb", "moviepy"):
            versions[package] = version
    return versions


def _episode_series(
    history: list[dict[str, Any]],
    keys: tuple[str, ...],
    count: int,
) -> list[dict[str, Any]]:
    episode_key, reward_key = keys[:2]
    # W&B can carry the last step into a media-only event.
    rows = [row for row in history if episode_key in row and reward_key in row]
    if [row[episode_key] for row in rows] != list(range(1, count + 1)):
        return []
    if any(not all(key in row for key in keys) for row in rows):
        return []
    return rows


def _matches_file(path: Path, digest: str | None) -> bool:
    if not path.is_file():
        return False
    if not digest:
        return True
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest() == digest
    except FileNotFoundError:
        return False


def recover_offline_runs(
    wandb_directory: Path,
    *,
    episodes: int,
    validation_episodes: int,
    test_episodes: int,
    seed: int,
    project: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return matching saved trials and evaluations, taking the newest valid run."""
    paths = sorted(wandb_directory.glob("offline-run-*/run-*.wandb"))
    if not paths:
        return [], []
    reader = _inspect_log("--help")
    if reader.returncode or "--json" not in reader.stdout:
        raise RuntimeError(
            "Offline recovery requires a working installation of W&B 0.31 or newer. "
            f"{reader.stderr.strip()}"
        )
    group_seeds = {
        (environment, algorithm): seed + 10_000 * env_index + 1_000 * algo_index
        for env_index, environment in enumerate(
            ("CartPole-v1", "Acrobot-v1", "MountainCar-v0")
        )
        for algo_index, algorithm in enumerate(("DQN", "DDQN"))
    }
    root = wandb_directory.parent
    agent_fields = {field.name for field in fields(AgentConfig)}
    trials = {}
    evaluations = {}
    for path in paths:
        run: dict[str, Any] = {}
        history = []
        summary: dict[str, Any] = {}
        platform_parts: dict[str, str] = {}
        finished = False
        for record in _read_log(path):
            event = record["type"]
            value = record.get(event, {})
            if event == "run":
                run.update(value)
            elif event == "history":
                history.append(value.get("item", {}))
            elif event == "summary":
                summary.update(value.get("update", {}))
            elif event == "environment":
                cpu = value.get("apple", {}).get("name") or value.get("cpu", {}).get("model")
                if cpu:
                    platform_parts["cpu"] = cpu
                if value.get("os"):
                    platform_parts["os"] = value["os"]
            elif event == "exit":
                exit_code = value.get("exitCode", value.get("exit_code", 0))
                not_complete = value.get("notComplete", value.get("not_complete", False))
                finished = exit_code == 0 and not not_complete

        if not finished or run.get("project") != project:
            continue
        config = run.get("config", {}).get("update", {})
        environment, algorithm = config.get("environment"), config.get("algorithm")
        group_seed = group_seeds.get((environment, algorithm))
        if group_seed is None or not agent_fields <= config.keys():
            continue
        job_type = run.get("jobType", run.get("job_type"))
        run_id = run.get("runId", run.get("run_id"))
        common = {
            "environment": environment,
            "algorithm": algorithm,
            "wandb_run_id": run_id,
            "wandb_url": None,
            "seed": config.get("seed"),
            "timing_platform": config.get("timing_platform") or " / ".join(
                platform_parts[key] for key in ("os", "cpu") if key in platform_parts
            ),
            "package_versions": config.get("package_versions") or _package_versions(path),
        }

        if job_type == "hyperparameter-comparison":
            expected = (episodes, validation_episodes, group_seed)
            counts_and_seed = (
                config.get("training_episodes"),
                config.get("validation_episodes"),
                config.get("seed"),
            )
            if counts_and_seed != expected:
                continue
            variant = config.get("variant", "")
            model_path = (
                root / "results" / "models" / f"{environment}-{algorithm}-{variant}.pt"
            )
            episode_history = _episode_series(history, TRAIN_METRICS, episodes)
            model_digest = summary.get("training/model_sha256")
            if not episode_history or not _matches_file(model_path, model_digest) or not all(
                key in summary for key in TRIAL_METRICS.values()
            ):
                continue
            trials[(environment, algorithm, variant)] = {
                **common,
                **{key: summary[metric] for key, metric in TRIAL_METRICS.items()},
                "variant": variant,
                "config": {key: config[key] for key in sorted(agent_fields)},
                "training_episodes": episodes,
                "validation_rewards": summary.get("validation/rewards"),
                "model_path": str(model_path),
                "episode_history": [
                    {key: row[key] for key in TRAIN_METRICS} for row in episode_history
                ],
            }
        elif job_type == "final-evaluation":
            if (config.get("test_episodes"), config.get("seed")) != (
                test_episodes, group_seed + 300_000
            ):
                continue
            variant = config.get("selected_variant", "")
            checkpoint_digest = config.get("checkpoint_sha256")
            if checkpoint_digest:
                checkpoint_path = (
                    root / "results" / "models" / f"{environment}-{algorithm}-{variant}.pt"
                )
                if not _matches_file(checkpoint_path, checkpoint_digest):
                    continue
            video_directory = root / "videos" / f"{environment}-{algorithm}"
            video_path = video_directory / f"{environment}-{algorithm}-episode-0.mp4"
            test_keys = tuple(f"test/{key}" for key in TEST_METRICS)
            episode_history = _episode_series(history, test_keys, test_episodes)
            if not episode_history or not all(
                f"test/{key}" in summary for key in TEST_SUMMARY_METRICS
            ):
                continue
            video_digest = next(
                (row["test/video.sha256"] for row in reversed(history)
                 if "test/video.sha256" in row),
                None,
            )
            if not _matches_file(video_path, video_digest):
                continue
            evaluations[(environment, algorithm, variant)] = {
                **common,
                "selected_variant": variant,
                "summary": {key: summary[f"test/{key}"] for key in TEST_SUMMARY_METRICS},
                "episodes": [
                    {
                        **{key: row[f"test/{key}"] for key in TEST_METRICS},
                        **{
                            key: bool(row[f"test/{key}"])
                            for key in ("terminated", "truncated")
                            if f"test/{key}" in row
                        },
                    }
                    for row in episode_history
                ],
                "video_path": str(video_path),
            }
    return list(trials.values()), list(evaluations.values())
