# Assignment 3 · DQN and Double DQN

**Feras Ashraf** (4230161) and **Yahia Ayman** (1220293)

View the training configurations, test charts, and evaluation videos together. [Weights & Biases experiment report](https://forge.coreweave.com/wandb/yahia182004-cairo-university/assignment3-dqn-wandb/reports/Assignment-3-DQN-and-Double-DQN--VmlldzoxODM3ODMxMA?accessToken=z6gixnl8ucucyajs0f2k30p53ntih8rgcj17bm1c76risoc20frezmm7lspazrzj)

Across 36 training runs and 600 held-out episodes, DQN learned the strongest CartPole policy. The selected Acrobot and MountainCar agents reached the time limit in all 400 of their final tests.

## Experimental design

We trained DQN and Double DQN (DDQN) on three Gymnasium environments using PyTorch. Both agents use a Q-network with two 128-unit ReLU layers, Adam, Huber loss, experience replay, and a target network refreshed every 1,000 training steps. DQN uses the maximum target-network value in its update. DDQN chooses the action with the online network and evaluates it with the target network. This separation is intended to reduce the overestimation bias associated with the maximization step. [Van Hasselt et al., 2016](https://arxiv.org/abs/1509.06461)

Each environment and algorithm had a baseline and five configurations that each changed one setting. Each of the 36 trials trained for 100 episodes. Within each environment and algorithm, the six configurations shared a training seed and validation episode seeds. We chose the highest mean return across 10 greedy validation episodes, using trial order to break ties. We tested the six selected checkpoints greedily for 100 episodes each on held-out reset seeds and recorded a separate demonstration episode per policy.

Training times are the measured wall-clock seconds for each selected trial up to the end of training. Longer training episodes can mean more updates even with the same episode budget. Each test episode's wall-clock time covers the environment and model steps after reset, without rendering. Test step counts and returns measure policy outcomes, while wall-clock test duration also varies with implementation and system load.

## Final test results

All test metrics are mean ± population standard deviation over 100 episodes. Higher return is better in each environment. The timing and return comparisons describe these runs, which used different seeds for DQN and DDQN.

| Environment | Method | Selected setup | Training (s) | Test return | Test steps | Test time (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| CartPole-v1 | DQN | Discount 0.95 | 9.61 | 146.09 ± 18.68 | 146.09 ± 18.68 | 26.17 ± 6.09 |
| CartPole-v1 | DDQN | Learning rate 0.0005 | 7.38 | 22.14 ± 6.81 | 22.14 ± 6.81 | 7.74 ± 2.92 |
| Acrobot-v1 | DQN | Baseline | 88.25 | −500.00 ± 0.00 | 500.00 ± 0.00 | 112.80 ± 26.50 |
| Acrobot-v1 | DDQN | Baseline | 112.04 | −500.00 ± 0.00 | 500.00 ± 0.00 | 146.24 ± 22.23 |
| MountainCar-v0 | DQN | Baseline | 11.89 | −200.00 ± 0.00 | 200.00 ± 0.00 | 7.86 ± 1.20 |
| MountainCar-v0 | DDQN | Baseline | 12.08 | −200.00 ± 0.00 | 200.00 ± 0.00 | 7.58 ± 0.60 |

### CartPole-v1

DQN trained in 9.61 s over 2,519 environment steps, compared with 7.38 s and 1,796 steps for DDQN. On test episodes, DQN balanced the pole for 123.95 more steps on average. DQN lasted 113–204 steps and DDQN 14–52 steps. The ranges never overlapped. DDQN had a smaller absolute standard deviation, but its episodes consistently ended much earlier. Neither policy reached the 500-step limit. The two-action control problem and reward at each step suit a value-based agent. Under this budget the selected DQN learned more useful balancing behavior, with substantial room to improve. [Gymnasium CartPole documentation](https://gymnasium.farama.org/environments/classic_control/cart_pole/#rewards)

![CartPole test episode length and wall-clock time for both policies](results/figures/CartPole-v1-test-episodes.png)

### Acrobot-v1

DDQN trained for 112.04 s over 27,720 environment steps, compared with 88.25 s and 24,771 steps for DQN. The two agents achieved the same final return. Every test episode used all 500 steps and returned −500 under both policies. The zero standard deviation in steps reflects repeated timeouts. Wall-clock durations still varied, with means of 112.80 ms for DQN and 146.24 ms for DDQN. Acrobot's three discrete torque choices suit Q-learning, but they must be applied in sequence to build momentum, and each non-goal step yields the same penalty. Neither learned greedy policy completed that swing-up within the tested budget. [Gymnasium Acrobot documentation](https://gymnasium.farama.org/environments/classic_control/acrobot/#rewards)

![Acrobot test episode length and wall-clock time for both policies](results/figures/Acrobot-v1-test-episodes.png)

### MountainCar-v0

The selected baselines both trained on 20,000 transitions and took similar wall-clock times, 11.89 s for DQN and 12.08 s for DDQN. Both timed out after 200 steps in every final test, and the termination flags confirm that neither reached the goal. The flat step counts show repeatable failure, with minor variation in wall-clock time. The small observation vector and three actions fit a Q-network, but the car must first build momentum by moving away from the goal. The uniform step penalty offers little guidance for discovering this sequence. The observed results show that the tested exploration schedules and 100-episode budget were insufficient for these agents to learn a reliable policy. [Gymnasium MountainCar documentation](https://gymnasium.farama.org/environments/classic_control/mountain_car/#reward)

![MountainCar test episode length and wall-clock time for both policies](results/figures/MountainCar-v0-test-episodes.png)

## Hyperparameter effects

The tables compare the mean return over all 100 training episodes, during which exploration is active, with the 10-episode greedy validation return. The five variants test a shorter discount horizon, faster exploration decay, a smaller optimizer step, a shorter replay history, and smaller replay batches. Batch size also sets how many transitions must be collected before the first update.

![Rolling training returns and final greedy validation means from W&B histories](results/figures/training-validation-returns.png)

### CartPole-v1

| Setting | DQN train | DQN validation | DDQN train | DDQN validation |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 25.05 | 34.60 | 19.99 | 17.00 |
| Discount factor 0.99 → 0.95 | 25.19 | **127.20** | 20.92 | 9.10 |
| Epsilon decay 0.9995 → 0.999 | 29.06 | 24.10 | 19.10 | 9.10 |
| Learning rate 0.001 → 0.0005 | 21.69 | 9.30 | 17.96 | **22.90** |
| Replay capacity 50,000 → 10,000 | 25.05 | 34.60 | 19.99 | 17.00 |
| Learning batch size 64 → 32 | 22.48 | 17.40 | 17.71 | 16.40 |

Lowering the discount improved DQN validation by 92.60 points and reduced DDQN validation by 7.90. Faster epsilon decay gave DQN its highest mean training return, but lowered greedy validation for both methods. The smaller learning rate hurt DQN and gave DDQN its best validation result. The replay capacity change left both methods' curves and validation means identical because each baseline collected fewer than 10,000 transitions. The smaller batch lowered both training and validation returns.

### Acrobot-v1

| Setting | DQN train | DQN validation | DDQN train | DDQN validation |
| --- | ---: | ---: | ---: | ---: |
| Baseline | −246.81 | **−500.00** | −276.38 | **−500.00** |
| Discount factor 0.99 → 0.95 | −302.95 | −500.00 | −277.63 | −500.00 |
| Epsilon decay 0.9995 → 0.999 | −293.59 | −500.00 | −310.68 | −500.00 |
| Learning rate 0.001 → 0.0005 | −275.46 | −500.00 | −281.19 | −500.00 |
| Replay capacity 50,000 → 10,000 | −282.68 | −500.00 | −290.52 | −500.00 |
| Learning batch size 64 → 32 | −307.20 | −500.00 | −292.63 | −500.00 |

All five changes lowered the full-run training mean for both methods. The smaller batch caused the largest drop for DQN (60.39 points), and faster epsilon decay caused the largest drop for DDQN (34.30 points). Faster decay gave both methods a better return over the last 10 training episodes than their baselines. During baseline training, 90 DQN and 82 DDQN episodes reached the target before 500 steps under the evolving epsilon-greedy policies. Every final checkpoint averaged −500 on greedy validation, so the tie-break selected the baseline in both cases.

### MountainCar-v0

| Setting | DQN train | DQN validation | DDQN train | DDQN validation |
| --- | ---: | ---: | ---: | ---: |
| Baseline | −200.00 | **−200.00** | −200.00 | **−200.00** |
| Discount factor 0.99 → 0.95 | −199.91 | −200.00 | −200.00 | −200.00 |
| Epsilon decay 0.9995 → 0.999 | −200.00 | −200.00 | −200.00 | −200.00 |
| Learning rate 0.001 → 0.0005 | −200.00 | −200.00 | −200.00 | −200.00 |
| Replay capacity 50,000 → 10,000 | −200.00 | −200.00 | −200.00 | −200.00 |
| Learning batch size 64 → 32 | −199.44 | −200.00 | −200.00 | −200.00 |

Lowering the discount and reducing the batch size yielded one and two DQN training episodes, respectively, that finished before the step limit. Faster epsilon decay, a smaller learning rate, and reduced replay capacity left the observed training mean at −200 for both methods. All five DDQN variants also scored −200 in training. Every configuration tied at −200 on greedy validation, so the baseline was selected for each method.

## Scope and artifacts

The analysis uses one training run per configuration, and DQN and DDQN used different seeds. The 100 test episodes measure variability across starting states for a single saved checkpoint. They do not measure variation across independent training runs. The one-setting-at-a-time design estimates the effects of these changes around the particular baseline. The measured training times include runs of different lengths in environment steps, so the timing differences cannot be attributed solely to the target update.

CartPole and Acrobot results came from completed W&B runs on Windows 11 with an Intel Core i7-1355U and PyTorch 2.15.0. The MountainCar sweep was completed on arm64 macOS with PyTorch 2.9.1, including a rerun of the original DQN baseline to keep MountainCar timing on one machine. All analyzed runs used Gymnasium 1.4.0. Compare wall-clock timings within an environment because the runs span two machines.

Weights & Biases tracked per-episode training returns, exploration, losses, validation summaries, and final tests. The [offline W&B chart bundle](results/wandb-charts.zip) contains 15 native charts and their data. The [setup instructions](README.md#weights--biases) show how to publish the charts to an authenticated W&B project from the saved data.

The complete trial and test records are in [experiments.json](results/experiments.json), [trials.csv](results/trials.csv), and [test_episodes.csv](results/test_episodes.csv). The [recordings](videos/) show one greedy episode per environment and algorithm.

To regenerate the report figures, install Matplotlib and run `python plot_report.py`.
