"""Small PyTorch DQN and Double DQN implementation for Gymnasium."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class AgentConfig:
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.9995
    learning_rate: float = 1e-3
    replay_memory_size: int = 50_000
    batch_size: int = 64
    target_update_interval: int = 1_000


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("Replay buffer capacity must be positive.")
        self.memory: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(
            maxlen=capacity
        )

    def __len__(self) -> int:
        return len(self.memory)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
    ) -> None:
        self.memory.append(
            (state.copy(), action, reward, next_state.copy(), terminated)
        )

    def sample(
        self, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if batch_size > len(self.memory):
            raise ValueError("Cannot sample more transitions than the buffer contains.")
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, terminated = zip(*batch)
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(terminated, dtype=np.float32),
        )


class QNetwork(nn.Module):
    def __init__(self, observation_size: int, action_count: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(observation_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_count),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.layers(state)


class DQNAgent:
    """DQN agent; set double_dqn=True to use Double DQN targets."""

    def __init__(
        self,
        observation_size: int,
        action_count: int,
        config: AgentConfig,
        *,
        double_dqn: bool = False,
        device: torch.device | None = None,
    ) -> None:
        if observation_size <= 0 or action_count <= 0:
            raise ValueError("Observation and action dimensions must be positive.")
        if config.batch_size <= 0 or config.target_update_interval <= 0:
            raise ValueError("Batch size and target update interval must be positive.")
        if not 0.0 <= config.gamma <= 1.0:
            raise ValueError("Discount factor must be between 0 and 1.")
        if not 0.0 < config.epsilon_decay <= 1.0:
            raise ValueError("Epsilon decay must be in (0, 1].")

        self.config = config
        self.double_dqn = double_dqn
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.online_network = QNetwork(observation_size, action_count).to(self.device)
        self.target_network = QNetwork(observation_size, action_count).to(self.device)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()
        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(), lr=config.learning_rate
        )
        self.replay_buffer = ReplayBuffer(config.replay_memory_size)
        self.action_count = action_count
        self.steps = 0

    @property
    def epsilon(self) -> float:
        return max(
            self.config.epsilon_end,
            self.config.epsilon_start * self.config.epsilon_decay**self.steps,
        )

    def select_action(self, state: np.ndarray, *, explore: bool = True) -> int:
        if explore and random.random() < self.epsilon:
            action = random.randrange(self.action_count)
        else:
            state_tensor = torch.as_tensor(
                state, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            with torch.no_grad():
                action = int(self.online_network(state_tensor).argmax(dim=1).item())
        if explore:
            self.steps += 1
        return action

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
    ) -> None:
        self.replay_buffer.add(state, action, reward, next_state, terminated)

    def learn(self) -> float | None:
        if len(self.replay_buffer) < self.config.batch_size:
            return None

        states, actions, rewards, next_states, terminated = self.replay_buffer.sample(
            self.config.batch_size
        )
        states_tensor = torch.as_tensor(states, device=self.device)
        actions_tensor = torch.as_tensor(actions, device=self.device).unsqueeze(1)
        rewards_tensor = torch.as_tensor(rewards, device=self.device)
        next_states_tensor = torch.as_tensor(next_states, device=self.device)
        terminated_tensor = torch.as_tensor(terminated, device=self.device)

        current_values = self.online_network(states_tensor).gather(1, actions_tensor)
        with torch.no_grad():
            if self.double_dqn:
                next_actions = self.online_network(next_states_tensor).argmax(
                    dim=1, keepdim=True
                )
                next_values = self.target_network(next_states_tensor).gather(
                    1, next_actions
                ).squeeze(1)
            else:
                next_values = self.target_network(next_states_tensor).max(dim=1).values
            target_values = rewards_tensor + self.config.gamma * (
                1.0 - terminated_tensor
            ) * next_values

        loss = nn.functional.smooth_l1_loss(
            current_values.squeeze(1), target_values
        )
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_network.parameters(), max_norm=10.0)
        self.optimizer.step()
        return float(loss.item())

    def update_target_network(self) -> None:
        self.target_network.load_state_dict(self.online_network.state_dict())

    def save(self, path: str) -> None:
        torch.save(self.online_network.state_dict(), path)

    def load(self, path: str) -> None:
        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        self.online_network.load_state_dict(state_dict)
        self.update_target_network()


class DDQNAgent(DQNAgent):
    """Double DQN uses the online network to select and target network to evaluate."""

    def __init__(
        self,
        observation_size: int,
        action_count: int,
        config: AgentConfig,
        *,
        device: torch.device | None = None,
    ) -> None:
        super().__init__(
            observation_size,
            action_count,
            config,
            double_dqn=True,
            device=device,
        )
