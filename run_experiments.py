"""Train, compare, evaluate, and track DQN/DDQN on the assignment environments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import wandb

from dqn import AgentConfig, DDQNAgent, DQNAgent


ENVIRONMENTS = ("CartPole-v1", "Acrobot-v1", "MountainCar-v0")
ALGORITHMS = ("DQN", "DDQN")
BASE_CONFIG = AgentConfig()
VARIANTS: tuple[tuple[str, AgentConfig], ...] = (
    ("baseline", BASE_CONFIG),
    ("gamma_0.95", replace(BASE_CONFIG, gamma=0.95)),
    ("epsilon_decay_0.999", replace(BASE_CONFIG, epsilon_decay=0.999)),
    ("learning_rate_0.0005", replace(BASE_CONFIG, learning_rate=5e-4)),
    ("replay_memory_10000", replace(BASE_CONFIG, replay_memory_size=10_000)),
    ("batch_size_32", replace(BASE_CONFIG, batch_size=32)),
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_agent(
    algorithm: str,
    observation_size: int,
    action_count: int,
    config: AgentConfig,
) -> DQNAgent:
    agent_type = DDQNAgent if algorithm == "DDQN" else DQNAgent
    return agent_type(observation_size, action_count, config)


def evaluate(
    agent: DQNAgent,
    env: gym.Env,
    episode_count: int,
    seed: int,
) -> list[dict[str, float | int | bool]]:
    episodes: list[dict[str, float | int | bool]] = []
    for episode_index in range(episode_count):
        state, _ = env.reset(seed=seed + episode_index)
        total_reward = 0.0
        steps = 0
        started = time.perf_counter()
        while True:
            action = agent.select_action(state, explore=False)
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            steps += 1
            if terminated or truncated:
                break
        episodes.append(
            {
                "episode": episode_index + 1,
                "reward": total_reward,
                "steps": steps,
                "terminated": terminated,
                "truncated": truncated,
                "duration_seconds": time.perf_counter() - started,
            }
        )
    return episodes


def run_metadata() -> dict[str, Any]:
    return {
        "timing_platform": f"{platform.system()} {platform.machine()}",
        "package_versions": {
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "wandb": wandb.__version__,
        },
    }


def run_trial(
    env_id: str,
    algorithm: str,
    variant_name: str,
    config: AgentConfig,
    episodes: int,
    validation_episodes: int,
    seed: int,
    project: str,
    wandb_mode: str,
) -> dict[str, Any]:
    set_seed(seed)
    metadata = run_metadata()
    run = wandb.init(
        project=project,
        name=f"{env_id}-{algorithm}-{variant_name}",
        group=f"{env_id}-{algorithm}",
        job_type="hyperparameter-comparison",
        mode=wandb_mode,
        config={
            "environment": env_id,
            "algorithm": algorithm,
            "variant": variant_name,
            "training_episodes": episodes,
            "validation_episodes": validation_episodes,
            "seed": seed,
            **asdict(config),
            **metadata,
        },
        settings=wandb.Settings(disable_git=True, disable_code=True),
    )
    env = gym.make(env_id)
    try:
        run.define_metric("episode")
        run.define_metric("train/*", step_metric="episode")
        started = time.perf_counter()
        observation_size = int(np.prod(env.observation_space.shape))
        agent = create_agent(
            algorithm, observation_size, env.action_space.n, config
        )
        returns: list[float] = []
        episode_history: list[dict[str, float | int]] = []
        for episode_index in range(episodes):
            state, _ = env.reset(seed=seed + episode_index)
            total_reward = 0.0
            episode_steps = 0
            episode_losses: list[float] = []
            while True:
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                agent.remember(state, action, reward, next_state, terminated)
                loss = agent.learn()
                if loss is not None:
                    episode_losses.append(loss)
                if agent.steps % config.target_update_interval == 0:
                    agent.update_target_network()
                total_reward += float(reward)
                episode_steps += 1
                state = next_state
                if terminated or truncated:
                    break

            returns.append(total_reward)
            metrics = {
                "episode": episode_index + 1,
                "train/episode_return": total_reward,
                "train/episode_steps": episode_steps,
                "train/epsilon": agent.epsilon,
                "train/mean_loss": statistics.fmean(episode_losses)
                if episode_losses
                else 0.0,
                "train/mean_return_last_10": statistics.fmean(returns[-10:]),
            }
            episode_history.append(metrics)
            run.log(metrics, step=episode_index + 1)

        training_seconds = time.perf_counter() - started
        validation_env = gym.make(env_id)
        try:
            validation = evaluate(
                agent,
                validation_env,
                validation_episodes,
                seed + 100_000,
            )
        finally:
            validation_env.close()
        mean_validation_reward = statistics.fmean(
            float(item["reward"]) for item in validation
        )
        validation_rewards = [item["reward"] for item in validation]
        run.summary["validation/rewards"] = validation_rewards
        run.summary["validation/mean_reward"] = mean_validation_reward
        run.summary["training/seconds"] = training_seconds
        run.summary["training/mean_reward"] = statistics.fmean(returns)
        run.log(
            {
                "validation/mean_reward": mean_validation_reward,
                "training/seconds": training_seconds,
            }
        )
        model_path = Path("results") / "models" / (
            f"{env_id}-{algorithm}-{variant_name}.pt"
        )
        model_path.parent.mkdir(parents=True, exist_ok=True)
        agent.save(str(model_path))
        run.summary["training/model_sha256"] = hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest()
        return {
            "environment": env_id,
            "algorithm": algorithm,
            "variant": variant_name,
            "config": asdict(config),
            "seed": seed,
            "training_episodes": episodes,
            "episode_history": episode_history,
            "training_seconds": training_seconds,
            "mean_training_reward": statistics.fmean(returns),
            "mean_validation_reward": mean_validation_reward,
            "validation_rewards": validation_rewards,
            "model_path": str(model_path),
            "wandb_run_id": run.id,
            "wandb_url": run.url,
            **metadata,
        }
    finally:
        env.close()
        run.finish()


def record_video(
    agent: DQNAgent,
    env_id: str,
    algorithm: str,
    video_directory: Path,
    seed: int,
) -> Path:
    env = gym.make(env_id, render_mode="rgb_array")
    recorder = gym.wrappers.RecordVideo(
        env,
        video_folder=str(video_directory),
        episode_trigger=lambda episode_id: episode_id == 0,
        name_prefix=f"{env_id}-{algorithm}",
    )
    try:
        evaluate(agent, recorder, episode_count=1, seed=seed)
    finally:
        recorder.close()
    videos = sorted(
        video_directory.glob(f"{env_id}-{algorithm}-episode-0.mp4")
    )
    if not videos:
        raise FileNotFoundError(
            f"RecordVideo did not create an MP4 for {env_id} {algorithm}."
        )
    return videos[-1]


def summarize_episodes(
    episodes: list[dict[str, float | int | bool]],
) -> dict[str, float]:
    return {
        "mean_reward": statistics.fmean(float(item["reward"]) for item in episodes),
        "std_reward": statistics.pstdev(
            float(item["reward"]) for item in episodes
        ),
        "mean_steps": statistics.fmean(float(item["steps"]) for item in episodes),
        "std_steps": statistics.pstdev(float(item["steps"]) for item in episodes),
        "mean_duration_seconds": statistics.fmean(
            float(item["duration_seconds"]) for item in episodes
        ),
        "std_duration_seconds": statistics.pstdev(
            float(item["duration_seconds"]) for item in episodes
        ),
    }


def run_final_evaluation(
    env_id: str,
    algorithm: str,
    variant_name: str,
    config: AgentConfig,
    model_path: str,
    test_episodes: int,
    seed: int,
    project: str,
    wandb_mode: str,
) -> dict[str, Any]:
    env = gym.make(env_id)
    try:
        agent = create_agent(
            algorithm,
            int(np.prod(env.observation_space.shape)),
            env.action_space.n,
            config,
        )
        agent.load(model_path)
    finally:
        env.close()

    metadata = run_metadata()
    run = wandb.init(
        project=project,
        name=f"{env_id}-{algorithm}-{variant_name}-final-test",
        group=f"{env_id}-{algorithm}",
        job_type="final-evaluation",
        mode=wandb_mode,
        config={
            "environment": env_id,
            "algorithm": algorithm,
            "selected_variant": variant_name,
            "test_episodes": test_episodes,
            "seed": seed,
            "checkpoint_sha256": hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
            **asdict(config),
            **metadata,
        },
        settings=wandb.Settings(disable_git=True, disable_code=True),
    )
    test_env = gym.make(env_id)
    try:
        run.define_metric("test/episode")
        run.define_metric("test/*", step_metric="test/episode")
        episodes = evaluate(agent, test_env, test_episodes, seed)
        summary = summarize_episodes(episodes)
        for item in episodes:
            run.log(
                {
                    "test/episode": item["episode"],
                    "test/reward": item["reward"],
                    "test/steps": item["steps"],
                    "test/terminated": int(item["terminated"]),
                    "test/truncated": int(item["truncated"]),
                    "test/duration_seconds": item["duration_seconds"],
                }
            )
        for metric, value in summary.items():
            run.summary[f"test/{metric}"] = value
        video_path = record_video(
            agent,
            env_id,
            algorithm,
            Path("videos") / f"{env_id}-{algorithm}",
            seed + 200_000,
        )
        run.log({"test/video": wandb.Video(str(video_path), format="mp4")})
        return {
            "environment": env_id,
            "algorithm": algorithm,
            "selected_variant": variant_name,
            "seed": seed,
            "summary": summary,
            "episodes": episodes,
            "video_path": str(video_path),
            "wandb_run_id": run.id,
            "wandb_url": run.url,
            **metadata,
        }
    finally:
        test_env.close()
        run.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--validation-episodes", type=int, default=10)
    parser.add_argument("--test-episodes", type=int, default=100)
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=1,
        help="CPU threads for PyTorch; one thread is faster for these small networks.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default="assignment3-dqn-wandb")
    parser.add_argument(
        "--wandb-mode", choices=("online", "offline"), default="online"
    )
    parser.add_argument(
        "--resume-offline",
        action="store_true",
        help="Reuse matching finished W&B runs and local checkpoints in wandb/.",
    )
    args = parser.parse_args()
    if min(args.episodes, args.validation_episodes, args.test_episodes) <= 0:
        parser.error("Episode counts must all be positive.")
    if args.torch_threads <= 0:
        parser.error("--torch-threads must be positive.")

    torch.set_num_threads(args.torch_threads)
    if args.wandb_mode == "online" and not wandb.login(
        prompt=False, relogin=False
    ):
        raise RuntimeError(
            "W&B is not authenticated. Sign in on this computer, then rerun; "
            "or pass --wandb-mode offline to save runs for later sync."
        )

    cached_trials = {}
    cached_evaluations = {}
    if args.resume_offline:
        from recover_wandb import recover_offline_runs

        old_trials, old_evaluations = recover_offline_runs(
            Path("wandb"),
            episodes=args.episodes,
            validation_episodes=args.validation_episodes,
            test_episodes=args.test_episodes,
            seed=args.seed,
            project=args.project,
        )
        cached_trials = {
            (row["environment"], row["algorithm"], row["variant"]): row
            for row in old_trials
        }
        cached_evaluations = {
            (row["environment"], row["algorithm"], row["selected_variant"]): row
            for row in old_evaluations
        }
        print(
            f"Recovered {len(cached_trials)} training runs and "
            f"{len(cached_evaluations)} final evaluations.",
            flush=True,
        )

    trials: list[dict[str, Any]] = []
    evaluations: list[dict[str, Any]] = []
    for env_index, env_id in enumerate(ENVIRONMENTS):
        for algorithm_index, algorithm in enumerate(ALGORITHMS):
            group_seed = args.seed + env_index * 10_000 + algorithm_index * 1_000
            group_trials = []
            for variant_name, config in VARIANTS:
                trial = cached_trials.get((env_id, algorithm, variant_name))
                if trial is None or trial["config"] != asdict(config):
                    print(f"Training {env_id} {algorithm} {variant_name}", flush=True)
                    trial = run_trial(
                        env_id,
                        algorithm,
                        variant_name,
                        config,
                        args.episodes,
                        args.validation_episodes,
                        group_seed,
                        args.project,
                        args.wandb_mode,
                    )
                group_trials.append(trial)
            trials.extend(group_trials)
            best = max(
                group_trials, key=lambda item: item["mean_validation_reward"]
            )
            selected_key = (env_id, algorithm, best["variant"])
            evaluation = (
                cached_evaluations.get(selected_key)
                if best is cached_trials.get(selected_key)
                else None
            )
            if evaluation is None:
                print(f"Evaluating {env_id} {algorithm} {best['variant']}", flush=True)
                evaluation = run_final_evaluation(
                    env_id,
                    algorithm,
                    best["variant"],
                    AgentConfig(**best["config"]),
                    best["model_path"],
                    args.test_episodes,
                    group_seed + 300_000,
                    args.project,
                    args.wandb_mode,
                )
            evaluations.append(evaluation)

    write_results(trials, evaluations)


def write_results(
    trials: list[dict[str, Any]],
    evaluations: list[dict[str, Any]],
) -> None:
    results_directory = Path("results")
    results_directory.mkdir(exist_ok=True)
    (results_directory / "experiments.json").write_text(
        json.dumps({"trials": trials, "evaluations": evaluations}, indent=2),
        encoding="utf-8",
    )
    (results_directory / "evaluations.json").write_text(
        json.dumps(evaluations, indent=2),
        encoding="utf-8",
    )
    with (results_directory / "test_episodes.csv").open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=(
                "environment",
                "algorithm",
                "selected_variant",
                "episode",
                "reward",
                "steps",
                "duration_seconds",
                "terminated",
                "truncated",
            ),
        )
        writer.writeheader()
        for result in evaluations:
            for episode in result["episodes"]:
                writer.writerow(
                    {
                        "environment": result["environment"],
                        "algorithm": result["algorithm"],
                        "selected_variant": result["selected_variant"],
                        **episode,
                    }
                )
    with (results_directory / "trials.csv").open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:
        fieldnames = (
            "environment",
            "algorithm",
            "variant",
            "mean_training_reward",
            "mean_validation_reward",
            "training_seconds",
            "timing_platform",
            "wandb_run_id",
            "wandb_url",
        )
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {name: trial.get(name) for name in fieldnames} for trial in trials
        )
    print(f"Completed {len(trials)} training runs and {len(evaluations)} evaluations.")
    print(f"Saved result files. Videos are in {Path('videos').resolve()}.")


if __name__ == "__main__":
    main()
