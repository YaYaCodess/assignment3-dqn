"""Train matched DQN and DDQN configurations with exactly 100 training episodes."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import tempfile
from statistics import fmean
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch

from dqn import AgentConfig
from followup_experiment import MountainCarFeatures, potential
from run_experiments import create_agent, evaluate, run_metadata, set_seed

EPISODES = 100
SEEDS = {"CartPole-v1": 42, "Acrobot-v1": 7042, "MountainCar-v0": 8042}
OUTPUT = Path("results/trained_100_episodes")


class ScaledCartPole(gym.ObservationWrapper):
    """Bring the position, velocities and angle to comparable numerical scales."""

    scale = np.array([2.4, 3.0, 0.21, 3.5], dtype=np.float32)

    def __init__(self, env):
        super().__init__(env)
        space = env.observation_space
        self.observation_space = gym.spaces.Box(
            space.low / self.scale, space.high / self.scale, dtype=np.float32
        )

    def observation(self, state):
        return state / self.scale


def make_env(env_id, render_mode=None):
    env = gym.make(env_id, render_mode=render_mode)
    if env_id == "CartPole-v1":
        return ScaledCartPole(env)
    if env_id == "MountainCar-v0":
        return MountainCarFeatures(env)
    return env


def agent_config(env_id: str) -> AgentConfig:
    if env_id == "CartPole-v1":
        return AgentConfig(
            epsilon_start=0.30,
            epsilon_end=0.02,
            epsilon_decay=0.997,
            target_update_interval=100,
        )
    if env_id == "Acrobot-v1":
        return AgentConfig(
            gamma=0.99,
            learning_rate=0.0005,
            epsilon_decay=0.9999,
            target_update_interval=500,
        )
    return AgentConfig(
        learning_rate=0.0005, epsilon_decay=0.9999, target_update_interval=500
    )


def train(env_id: str, algorithm: str, output: Path, seed: int) -> None:
    dest = output / f"{env_id}-{algorithm}-seed{seed}"
    if dest.exists():
        raise FileExistsError(dest)
    output.mkdir(parents=True, exist_ok=True)
    config = agent_config(env_id)
    validation_seed, test_seed, video_seed = (
        seed + 1_000_000,
        seed + 4_000_000,
        seed + 5_000_000,
    )
    if env_id == "Acrobot-v1":
        validation_seed = seed + 45_000
    set_seed(seed)
    history, validations = [], []
    training_seconds = 0.0
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        staging = Path(scratch)
        with make_env(env_id) as env, make_env(env_id) as validation_env:
            agent = create_agent(
                algorithm, env.observation_space.shape[0], env.action_space.n, config
            )
            for episode in range(1, EPISODES + 1):
                started = perf_counter()
                state, _ = env.reset(seed=seed + episode - 1)
                episode_return = 0.0
                episode_steps = 0
                while True:
                    action = agent.select_action(state)
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    training_reward = reward
                    if env_id == "MountainCar-v0":
                        next_potential = 0.0 if terminated else potential(next_state)
                        training_reward += 100 * int(terminated) + 25 * (
                            config.gamma * next_potential - potential(state)
                        )
                    agent.remember(
                        state, action, training_reward, next_state, terminated
                    )
                    agent.learn()
                    if agent.steps % config.target_update_interval == 0:
                        agent.update_target_network()
                    episode_return += reward
                    episode_steps += 1
                    state = next_state
                    if terminated or truncated:
                        break
                training_seconds += perf_counter() - started
                history.append(
                    {
                        "episode": episode,
                        "train/episode_return": episode_return,
                        "train/episode_steps": episode_steps,
                        "train/epsilon": agent.epsilon,
                        "train/mean_return_last_10": fmean(
                            [row["train/episode_return"] for row in history[-9:]]
                            + [episode_return]
                        ),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                        "end_step": agent.steps,
                    }
                )
                if episode % 5 == 0:
                    rows = evaluate(agent, validation_env, 10, validation_seed)
                    returns = [row["reward"] for row in rows]
                    check = {
                        "episode": episode,
                        "steps": agent.steps,
                        "mean_return": fmean(returns),
                        "returns": returns,
                    }
                    validations.append(check)
                    print(dest.name, check["episode"], check["mean_return"], flush=True)
            model = staging / "checkpoint.pt"
            agent.save(str(model))
            agent.load(str(model))
            tests = evaluate(agent, validation_env, 100, test_seed)

        with gym.wrappers.RecordVideo(
            make_env(env_id, "rgb_array"),
            str(staging / "recording"),
            episode_trigger=lambda episode: episode == 0,
            name_prefix="demo",
        ) as recorder:
            demo = evaluate(agent, recorder, 1, video_seed)[0]
        video = staging / "demo-episode-0.mp4"
        (staging / "recording" / video.name).rename(video)
        (staging / "recording").rmdir()
        result = {
            "environment": env_id,
            "algorithm": algorithm,
            "seed": seed,
            "training_episodes": EPISODES,
            "training_seconds": training_seconds,
            "config": asdict(config),
            "episode_history": history,
            "validations": validations,
            "validation_seed": validation_seed,
            "checkpoint": validations[-1],
            "test_seed": test_seed,
            "episodes": tests,
            "video_seed": video_seed,
            "demo": demo,
            "checkpoint_file": model.name,
            "checkpoint_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "video_file": video.name,
            "video_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
            **run_metadata(),
        }
        (staging / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        staging.rename(dest)
    print(
        dest.name,
        "test",
        fmean(row["reward"] for row in tests),
        "demo",
        demo["steps"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("environment", choices=SEEDS)
    parser.add_argument("algorithm", choices=("DQN", "DDQN"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(
        args.environment,
        args.algorithm,
        args.output,
        SEEDS[args.environment] if args.seed is None else args.seed,
    )
