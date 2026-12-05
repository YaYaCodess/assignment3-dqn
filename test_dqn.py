import unittest

import numpy as np
import torch

from dqn import AgentConfig, DDQNAgent, DQNAgent, ReplayBuffer


class ReplayBufferTests(unittest.TestCase):
    def test_capacity_discards_oldest_transition(self) -> None:
        buffer = ReplayBuffer(2)
        buffer.add(np.array([0]), 0, 0.0, np.array([1]), False)
        buffer.add(np.array([1]), 1, 1.0, np.array([2]), False)
        buffer.add(np.array([2]), 0, 2.0, np.array([3]), True)

        self.assertEqual(len(buffer), 2)
        states, _, _, _, _ = buffer.sample(2)
        self.assertNotIn(0.0, states[:, 0])


class AgentTests(unittest.TestCase):
    def test_greedy_evaluation_preserves_training_schedule(self) -> None:
        agent = DDQNAgent(4, 2, AgentConfig())
        state = np.zeros(4, dtype=np.float32)
        agent.select_action(state)
        steps, epsilon = agent.steps, agent.epsilon
        agent.select_action(state, explore=False)
        self.assertEqual(agent.steps, steps)
        self.assertEqual(agent.epsilon, epsilon)

    def test_dqn_and_ddqn_select_actions_and_learn(self) -> None:
        config = AgentConfig(batch_size=2, replay_memory_size=4)
        for agent_type in (DQNAgent, DDQNAgent):
            with self.subTest(agent=agent_type.__name__):
                agent = agent_type(4, 2, config)
                state = np.zeros(4, dtype=np.float32)
                self.assertIn(agent.select_action(state), (0, 1))
                agent.remember(state, 0, 1.0, state, False)
                agent.remember(state, 1, 0.0, state, True)

                self.assertIsNotNone(agent.learn())

    def test_terminal_transition_has_no_bootstrap(self) -> None:
        config = AgentConfig(batch_size=1, replay_memory_size=2, gamma=1.0)
        agent = DQNAgent(1, 2, config)
        with torch.no_grad():
            for parameter in agent.online_network.parameters():
                parameter.zero_()
            for parameter in agent.target_network.parameters():
                parameter.zero_()
            agent.target_network.layers[-1].bias[0] = 100.0
        agent.remember(
            np.array([0.0], dtype=np.float32),
            0,
            1.0,
            np.array([0.0], dtype=np.float32),
            True,
        )

        loss = agent.learn()

        self.assertAlmostEqual(loss or 0.0, 0.5)


if __name__ == "__main__":
    unittest.main()
