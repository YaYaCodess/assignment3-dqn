"""Run the separate, fixed-step follow-up. Original submission artifacts are read-only inputs."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import gymnasium as gym
import numpy as np
import torch

from dqn import AgentConfig
from run_experiments import create_agent, evaluate, run_metadata, set_seed

# The two methods use the same protocol and seed streams within each environment.
BUDGETS = {"CartPole-v1": 40_000, "Acrobot-v1": 80_000, "MountainCar-v0": 100_000}
CONFIG = AgentConfig(
    learning_rate=0.0005, epsilon_decay=0.9999, target_update_interval=500
)
OUT = Path("results/followup")


class MountainCarFeatures(gym.ObservationWrapper):
    """Express position and velocity on comparable scales."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)

    def observation(self, state):
        return np.array([(state[0] + 0.3) / 0.9, state[1] / 0.07], dtype=np.float32)


def make_env(env_id, render_mode=None):
    env = gym.make(env_id, render_mode=render_mode)
    return MountainCarFeatures(env) if env_id == "MountainCar-v0" else env


def potential(features):
    position, velocity = features[0] * 0.9 - 0.3, features[1] * 0.07
    return 1 + math.sin(3 * position) + 600 * velocity**2


def run(env_id, algo):
    OUT.mkdir(parents=True, exist_ok=True)
    prefix = f"{env_id}-{algo}"
    model = OUT / f"{prefix}.pt"
    result_path = OUT / f"{prefix}.json"
    if model.exists() or result_path.exists():
        raise FileExistsError(f"Follow-up output already exists for {prefix}")
    budget = BUDGETS[env_id]
    seed = 6042 + 1000 * list(BUDGETS).index(env_id)
    set_seed(seed)
    validation_seed, test_seed, video_seed = (
        seed + 100_000,
        seed + 300_000,
        seed + 500_000,
    )
    training_returns, validations = [], []
    best_mean = float("-inf")
    best_step = 0
    with make_env(env_id) as env, make_env(env_id) as val_env:
        agent = create_agent(
            algo, env.observation_space.shape[0], env.action_space.n, CONFIG
        )
        state, _ = env.reset(seed=seed)
        episode_return = 0.0
        for step in range(1, budget + 1):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            learning_reward = reward
            if env_id == "MountainCar-v0":
                next_potential = 0.0 if terminated else potential(next_state)
                learning_reward += 100 * int(terminated) + 25 * (
                    CONFIG.gamma * next_potential - potential(state)
                )
            agent.remember(state, action, learning_reward, next_state, terminated)
            agent.learn()
            if step % CONFIG.target_update_interval == 0:
                agent.update_target_network()
            episode_return += reward
            state = next_state
            if terminated or truncated:
                training_returns.append(
                    {
                        "end_step": step,
                        "return": episode_return,
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                    }
                )
                state, _ = env.reset(seed=seed + len(training_returns))
                episode_return = 0.0
            if step % 5000 == 0:
                episodes = evaluate(agent, val_env, 10, validation_seed)
                mean = fmean(row["reward"] for row in episodes)
                validations.append(
                    {
                        "step": step,
                        "returns": [row["reward"] for row in episodes],
                        "mean": mean,
                    }
                )
                if mean > best_mean:
                    best_mean, best_step = mean, step
                    agent.save(str(model))
                assert agent.steps == step
                print(prefix, step, "validation", mean, "best", best_mean, flush=True)
        agent.load(str(model))
        tests = evaluate(agent, val_env, 100, test_seed)
    video_dir = Path("videos/followup/raw") / prefix
    with gym.wrappers.RecordVideo(
        make_env(env_id, "rgb_array"),
        str(video_dir),
        episode_trigger=lambda index: index == 0,
        name_prefix=prefix,
    ) as recorder:
        demo = evaluate(agent, recorder, 1, video_seed)[0]
    video_path = video_dir / f"{prefix}-episode-0.mp4"
    original_data = json.loads(Path("results/experiments.json").read_text())
    original = next(
        e
        for e in original_data["evaluations"]
        if (e["algorithm"], e["environment"]) == (algo, env_id)
    )
    trial = next(
        t
        for t in original_data["trials"]
        if (t["environment"], t["algorithm"], t["variant"])
        == (env_id, algo, original["selected_variant"])
    )
    with gym.make(env_id) as original_env:
        old = create_agent(
            algo,
            original_env.observation_space.shape[0],
            original_env.action_space.n,
            AgentConfig(**trial["config"]),
        )
        old.load(trial["model_path"])
        original_tests = evaluate(old, original_env, 100, test_seed)
    result_path.write_text(
        json.dumps(
            {
                "environment": env_id,
                "algorithm": algo,
                "seed": seed,
                "config": asdict(CONFIG),
                "training_steps": budget,
                "training_episodes_completed": training_returns,
                "validation_seed": validation_seed,
                "validations": validations,
                "best_step": best_step,
                "test_seed": test_seed,
                "tests": tests,
                "original_tests_on_same_seeds": original_tests,
                "original_variant": trial["variant"],
                "video_seed": video_seed,
                "demo": demo,
                "model_path": str(model),
                "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                "video_path": str(video_path),
                "video_sha256": hashlib.sha256(video_path.read_bytes()).hexdigest(),
                **run_metadata(),
            },
            indent=2,
        )
    )
    print(
        prefix,
        "test mean",
        fmean(row["reward"] for row in tests),
        "demo",
        demo["reward"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("environment", choices=BUDGETS)
    parser.add_argument("algorithm", choices=("DQN", "DDQN"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.environment, args.algorithm)
