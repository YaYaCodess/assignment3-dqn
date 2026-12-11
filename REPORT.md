# Assignment 3 · DQN and Double DQN

**Feras Ashraf** (4230161) and **Yahia Ayman** (1220293)

View the training configurations, test charts, and evaluation videos together. [Weights & Biases experiment report](https://forge.coreweave.com/wandb/yahia182004-cairo-university/assignment3-dqn-wandb/reports/Assignment-3-DQN-and-Double-DQN--VmlldzoxODM3ODMxMA?accessToken=z6gixnl8ucucyajs0f2k30p53ntih8rgcj17bm1c76risoc20frezmm7lspazrzj)

The matched comparison uses weights saved after exactly 100 training episodes. Using native Gymnasium rewards throughout training and testing, DDQN met the objective in 3 of 3 fixed-seed recordings. The report below includes all 100 held-out tests per checkpoint and the original 36-run hyperparameter sweep.

## Matched 100-episode training

### Episode-100 results

Each row evaluates one saved checkpoint across 100 starting states. Return, steps and wall-clock duration are mean ± population standard deviation. CartPole rewards longer balance. Acrobot and MountainCar reward reaching the goal sooner.

| Environment | Method | Training steps | Training time (s) | Test return | Test steps | Test time (ms) | Objective met |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CartPole-v1 | DQN | 12,502 | 9.38 | 64.23 ± 8.20 | 64.23 ± 8.20 | 3.21 ± 1.00 | 0/100 |
| CartPole-v1 | DDQN | 18,493 | 23.00 | 500.00 ± 0.00 | 500.00 ± 0.00 | 23.38 ± 6.29 | 100/100 |
| Acrobot-v1 | DQN | 23,178 | 14.37 | −409.17 ± 123.51 | 409.55 ± 123.05 | 27.37 ± 10.24 | 38/100 |
| Acrobot-v1 | DDQN | 22,816 | 27.86 | −135.32 ± 67.46 | 136.30 ± 67.36 | 11.46 ± 5.54 | 98/100 |
| MountainCar-v0 | DQN | 19,430 | 11.04 | −124.61 ± 23.95 | 124.61 ± 23.95 | 4.90 ± 1.25 | 91/100 |
| MountainCar-v0 | DDQN | 19,145 | 12.06 | −115.26 ± 4.23 | 115.26 ± 4.23 | 4.90 ± 1.12 | 100/100 |

### Clips in the W&B galleries

Each clip shows one replay. The CartPole DQN clip uses the original sweep checkpoint. The MountainCar DQN clip shows one of the nine timeouts in its held-out tests.

| Environment | Agent | Checkpoint and example | Start seed | Steps | Video outcome |
| --- | --- | --- | ---: | ---: | --- |
| CartPole-v1 | DQN | Original sweep, γ 0.95 | 15099011 | 153 | [Balance lost after repeated left/right tilts](videos/annotated/report_examples/CartPole-v1-DQN.mp4) |
| CartPole-v1 | DDQN | Matched checkpoint, selected replay | 9872761 | 500 | [Balanced, moved 0.23 m right overall](videos/annotated/report_examples/CartPole-v1-DDQN.mp4) |
| Acrobot-v1 | DQN | Matched checkpoint, standard demo | 5007042 | 247 | [Goal reached](videos/annotated/trained_100_episodes/Acrobot-v1-DQN.mp4) |
| Acrobot-v1 | DDQN | Matched checkpoint, standard demo | 5007042 | 105 | [Goal reached](videos/annotated/trained_100_episodes/Acrobot-v1-DDQN.mp4) |
| MountainCar-v0 | DQN | Matched checkpoint, selected held-out timeout | 8008050 | 200 | [Timed out after five reversals](videos/annotated/report_examples/MountainCar-v0-DQN.mp4) |
| MountainCar-v0 | DDQN | Matched checkpoint, standard demo | 9008042 | 118 | [Flag reached](videos/annotated/trained_100_episodes/MountainCar-v0-DDQN.mp4) |

**CartPole-v1.** DQN balanced to 500 steps in 0/100 tests and DDQN in 100/100. Their mean episode lengths were 64.23 and 500.00 steps, respectively.

**Acrobot-v1.** DQN reached the goal in 38/100 tests and DDQN in 98/100. Their mean episode lengths were 409.55 and 136.30 steps, respectively.

**MountainCar-v0.** DQN reached the goal in 91/100 tests and DDQN in 100/100. Their mean episode lengths were 124.61 and 115.26 steps, respectively.

DDQN’s target separates action selection from evaluation. The scores compare these particular runs and seeds. They cannot attribute differences to overestimation because we did not measure estimation bias. Equal episode budgets also produce different transition counts and training durations.

### Matched training protocol

Both methods trained from random initialization for exactly 100 episodes per environment. Within each environment they used the same network architecture, learning settings, pseudorandom seed and reset sequence. The target calculation was the only algorithmic difference. Greedy validation ran every five episodes on the same ten starts without updating the networks. The matched tests and standard recordings used the weights saved after episode 100.

The 100 greedy test starts and standard recording starts were set independently of training and validation. Training seeds were 42 for CartPole, 7042 for Acrobot and 8042 for MountainCar. Each training reset uses the initial seed plus the zero-based episode index. Validation starts at seed +1,000,000 for CartPole and MountainCar and +45,000 for Acrobot. For CartPole and Acrobot, test starts at seed +4,000,000 and the standard recording uses seed +5,000,000. For MountainCar, test starts at seed +8,000,000 and the standard recording uses seed +9,000,000. Timing excludes validation, file writes and video recording. These runs were on arm64 macOS. Runs for different environments overlapped, so timing includes variable system load.

| Environment | Discount | Epsilon start → floor, decay per step | Learning rate | Replay | Batch | Target refresh |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| CartPole-v1 | 0.99 | **0.30 → 0.02, 0.997** | 0.001 | 50,000 | 64 | **100 steps** |
| Acrobot-v1 | 0.99 | **1.00 → 0.05, 0.9999** | **0.0005** | 50,000 | 64 | **500 steps** |
| MountainCar-v0 | 0.99 | **1.00 → 0.15, 0.99993** | 0.001 | 50,000 | 64 | **100 steps** |

Bold values highlight the exploration schedules and target refresh intervals used to train the recorded checkpoints, plus Acrobot’s lower learning rate. Both algorithms used the same settings within each environment.

### Hyperparameter effects and the current recordings

We changed several settings together for the current recordings. The earlier one-setting comparisons give context for each choice. Their validation scores are means over ten greedy episodes. The current success counts come from 100 held-out starts per checkpoint.

| Setting | What the one-setting comparisons showed | How it applies to the current videos |
| --- | --- | --- |
| Discount factor γ | Lowering γ from 0.99 to 0.95 raised CartPole DQN’s greedy validation mean from 34.60 to 127.20 and lowered DDQN’s from 17.00 to 9.10. | All six recorded policies use **0.99**. The effect of lowering γ depended on the algorithm in the sweep. |
| Epsilon decay | Faster decay gave CartPole DQN its highest exploratory training mean and lowered greedy validation for both methods. | CartPole starts at **0.30** and decays by **0.997** per step. Acrobot and MountainCar decay more slowly. MountainCar also held random training actions for up to 30 steps, which let the car build momentum. |
| Learning rate | Halving the rate to 0.0005 gave CartPole DDQN the highest greedy validation mean in the sweep (22.90). CartPole DQN’s validation mean fell from 34.60 to 9.30. | The current CartPole and MountainCar pairs use **0.001**. The Acrobot pair uses **0.0005**. These choices were evaluated together with the rest of each configuration. |
| Replay capacity | Reducing capacity to 10,000 left the CartPole results identical because those runs collected fewer than 10,000 transitions. | All current agents use **50,000** slots. Most of these runs exceed 10,000 transitions, so the earlier tie does not tell us how a smaller buffer would affect them. |
| Batch size | A batch of 32 lowered greedy validation for both CartPole agents. It produced two early exploratory finishes for MountainCar DQN, while greedy validation stayed at the time limit. | The current runs use **64** samples per update for both methods. |

The current DDQN recordings reach all three objectives. The matched tests give **100/100** for CartPole, **98/100** for Acrobot, and **100/100** for MountainCar. Settings such as scaling, exploration, and target refresh changed together, so the improvement is evidence for the full training configurations.


- **CartPole** used native rewards. Divide the four observation components by `[2.4, 3.0, 0.21, 3.5]` to put positions, angles and velocities on comparable numerical scales. A successful test balanced to 500 steps without a failure termination.
- **Acrobot** used native rewards and observations. A goal terminates the episode when the tip passes the target height.
- **MountainCar** used scaled position and velocity `((x + 0.3)/0.9, v/0.07)` with native rewards. During training, each epsilon-random action continued for up to 30 steps, stopping if the episode ended. This let exploration build momentum through sustained pushes. The exploration RNG used training seed +111,111. The agent learned from every native one-step transition. Greedy validation, tests, and demonstrations chose an action every step.

The matched runs use one training seed per environment. Each set of 100 tests varies the initial state for one checkpoint. The settings shown apply to both methods within each environment.

- [Episode lengths and measured durations for CartPole-v1](results/trained_100_episodes/figures/CartPole-v1-test-episodes.png)

- [Episode lengths and measured durations for Acrobot-v1](results/trained_100_episodes/figures/Acrobot-v1-test-episodes.png)

- [Episode lengths and measured durations for MountainCar-v0](results/trained_100_episodes/figures/MountainCar-v0-test-episodes.png)

[Saved configurations, checkpoints and native MP4 recordings](results/trained_100_episodes/) · [Training runner](train_100_episodes.py)

## Original hyperparameter sweep

We trained DQN and Double DQN (DDQN) on three Gymnasium environments using PyTorch. Both agents use a Q-network with two 128-unit ReLU layers, Adam, Huber loss, experience replay, and a target network refreshed every 1,000 training steps. DQN uses the maximum target-network value in its update. DDQN chooses the action with the online network and evaluates it with the target network. This separation is intended to reduce the overestimation bias associated with the maximization step. [Van Hasselt et al., 2016](https://arxiv.org/abs/1509.06461)

Each environment and algorithm had a baseline and five configurations that each changed one setting. Each trial trained for 100 episodes with an evolving epsilon-greedy policy. The agent chose a random action with probability epsilon, which decayed per training step to a floor of 0.05, and otherwise chose the action with the highest online Q-value. Within each environment and algorithm, the six configurations shared training and validation reset seeds. We chose the highest mean return across 10 episodes in which the final network acted greedily, using trial order to break ties. We then loaded each selected checkpoint for 100 greedy test episodes on held-out reset seeds and a separate recorded demonstration.

Training time covers the selected trial through its last training episode. The test timer starts after each reset and covers the model and environment steps in an unrendered evaluation. The test figures show both episode length in steps and wall-clock duration. System load can affect duration even when the episode length is fixed.

### Original sweep test results

All test metrics are mean ± population standard deviation over 100 episodes per checkpoint. Higher return is better in each environment.

| Environment | Method | Selected setup | Training (s) | Test return | Test steps | Test time (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| CartPole-v1 | DQN | Discount 0.95 | 9.61 | 146.09 ± 18.68 | 146.09 ± 18.68 | 26.17 ± 6.09 |
| CartPole-v1 | DDQN | Learning rate 0.0005 | 7.38 | 22.14 ± 6.81 | 22.14 ± 6.81 | 7.74 ± 2.92 |
| Acrobot-v1 | DQN | Baseline | 88.25 | −500.00 ± 0.00 | 500.00 ± 0.00 | 112.80 ± 26.50 |
| Acrobot-v1 | DDQN | Baseline | 112.04 | −500.00 ± 0.00 | 500.00 ± 0.00 | 146.24 ± 22.23 |
| MountainCar-v0 | DQN | Baseline | 11.89 | −200.00 ± 0.00 | 200.00 ± 0.00 | 7.86 ± 1.20 |
| MountainCar-v0 | DDQN | Baseline | 12.08 | −200.00 ± 0.00 | 200.00 ± 0.00 | 7.58 ± 0.60 |

### CartPole-v1

DQN trained in 9.61 s over 2,519 environment steps, compared with 7.38 s and 1,796 steps for DDQN. On test episodes, DQN balanced the pole for 123.95 more steps on average. DQN lasted 113–204 steps and DDQN 14–52 steps. The ranges never overlapped. DDQN had a smaller absolute standard deviation, but its episodes consistently ended much earlier. Neither policy reached the 500-step limit. The selected DQN had two scheduled target-network updates and DDQN had one. Different seeds, selected settings and transition counts prevent attributing this gap to the choice of target alone. The two-action control problem and reward at each step suit a value-based agent. Under this budget the selected DQN learned more useful balancing behavior, with substantial room to improve. [Gymnasium CartPole documentation](https://gymnasium.farama.org/environments/classic_control/cart_pole/#rewards)

![CartPole test episode length and wall-clock time for both policies](results/figures/CartPole-v1-test-episodes.png)

### Acrobot-v1

DDQN trained for 112.04 s over 27,720 environment steps, compared with 88.25 s and 24,771 steps for DQN. Every test used all 500 steps and returned −500 under both policies. Acrobot awards 0 on reaching the target and −1 on other steps, so the recorded returns show that neither policy reached the target. Wall-clock durations still varied, with means of 112.80 ms for DQN and 146.24 ms for DDQN. The three discrete torque choices suit a Q-network, but repeated torque choices must build momentum and the uniform penalty gives little feedback before the swing-up. [Gymnasium Acrobot documentation](https://gymnasium.farama.org/environments/classic_control/acrobot/#rewards)

![Acrobot test episode length and wall-clock time for both policies](results/figures/Acrobot-v1-test-episodes.png)

#### Acrobot training and test gap

The baseline training logs show 90 of 100 DQN episodes and 82 of 100 DDQN episodes reaching the target before 500 steps. The rolling 10-episode means peaked at −161.10 for DQN (episode 84) and −171.10 for DDQN (episode 88), then fell to −220.60 and −220.50 in the last 10 episodes. Even in those last 10, with epsilon at 0.05, DQN finished 9 episodes early and DDQN finished all 10. Late exploratory returns declined from their peaks and still included frequent successes.

Training updated the online network within episodes. Validation used the final online network's greedy actions, then the runner saved those weights. Test loaded them into a fresh agent and used greedy actions again. Replaying the saved Acrobot baselines reproduced all 10 validation and 100 test returns per agent at −500. The same checkpoints also scored −500 on all 100 original training reset seeds when evaluated greedily. A separate diagnostic on those same resets, with the checkpoints frozen and epsilon fixed at 0.05 (action RNG seed 2026), produced 0 early finishes for DQN and 8 for DDQN. [Agent and checkpoint code](dqn.py) · [Evaluation code](run_experiments.py)

In the 100 original tests, each frozen Acrobot policy chose torque −1 on all 50,000 steps, with a unique greedy action every time. The arm kept oscillating below the target.

Random actions helped some episodes of the frozen DDQN checkpoint in that diagnostic. The much larger gap to exploratory training may also reflect changes in the online policy during and between training episodes. Only the final checkpoint is available for each trial, so the greedy performance of earlier weights remains unknown.

### MountainCar-v0

The selected baselines both trained on 20,000 transitions and took similar wall-clock times, 11.89 s for DQN and 12.08 s for DDQN. Both timed out after 200 steps in every final test. The saved flags record truncation without goal termination. The flat step counts show consistent failure, with minor variation in wall-clock time. The small observation vector and three actions fit a Q-network, but the car must first build momentum by moving away from the goal. The uniform step penalty offers little guidance for discovering this sequence. On replay of the original 100 held-out starts, DDQN pushed right on all 20,000 steps and reached at most position −0.152, short of the +0.500 goal. DQN used all three actions and reached at most −0.129. The penalty and budget are plausible contributors, and the original design cannot isolate their effects. [Gymnasium MountainCar documentation](https://gymnasium.farama.org/environments/classic_control/mountain_car/#reward)

![MountainCar test episode length and wall-clock time for both policies](results/figures/MountainCar-v0-test-episodes.png)

## Hyperparameter effects

Training means average all 100 episodes under the evolving epsilon-greedy policy. Validation means average 10 greedy episodes from the final checkpoint of each trial. The 100-episode greedy tests above use only the selected checkpoint per environment and algorithm. The five variants reduce the weight on distant rewards, accelerate per-step exploration decay, reduce the Adam step size, limit stored replay transitions, or sample fewer transitions per update. The smaller batch also starts updates after 32 transitions instead of 64.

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

Lowering gamma improved DQN validation by 92.60 points and reduced DDQN validation by 7.90. Faster epsilon decay gave DQN its highest training mean and lowered greedy validation for both methods. A smaller learning rate reduced DQN validation and gave DDQN its best validation result. At 10,000 replay slots, both methods had identical returns to their baselines because their runs stayed below that capacity. A batch of 32 lowered both methods' training and validation means.

### Acrobot-v1

| Setting | DQN train | DQN validation | DDQN train | DDQN validation |
| --- | ---: | ---: | ---: | ---: |
| Baseline | −246.81 | **−500.00** | −276.38 | **−500.00** |
| Discount factor 0.99 → 0.95 | −302.95 | −500.00 | −277.63 | −500.00 |
| Epsilon decay 0.9995 → 0.999 | −293.59 | −500.00 | −310.68 | −500.00 |
| Learning rate 0.001 → 0.0005 | −275.46 | −500.00 | −281.19 | −500.00 |
| Replay capacity 50,000 → 10,000 | −282.68 | −500.00 | −290.52 | −500.00 |
| Learning batch size 64 → 32 | −307.20 | −500.00 | −292.63 | −500.00 |

Lower gamma, faster epsilon decay, a smaller learning rate, smaller replay capacity, and a batch of 32 all lowered the full-run training mean for both methods. The smaller batch had the largest drop for DQN (60.39 points), and faster decay had the largest drop for DDQN (34.30 points). Faster decay improved the last 10 exploratory training episodes for both methods. Every checkpoint averaged −500 in greedy validation, giving both baselines the tie-break.

### MountainCar-v0

| Setting | DQN train | DQN validation | DDQN train | DDQN validation |
| --- | ---: | ---: | ---: | ---: |
| Baseline | −200.00 | **−200.00** | −200.00 | **−200.00** |
| Discount factor 0.99 → 0.95 | −199.91 | −200.00 | −200.00 | −200.00 |
| Epsilon decay 0.9995 → 0.999 | −200.00 | −200.00 | −200.00 | −200.00 |
| Learning rate 0.001 → 0.0005 | −200.00 | −200.00 | −200.00 | −200.00 |
| Replay capacity 50,000 → 10,000 | −200.00 | −200.00 | −200.00 | −200.00 |
| Learning batch size 64 → 32 | −199.44 | −200.00 | −200.00 | −200.00 |

Lower gamma and a smaller batch yielded one and two DQN training episodes before the step limit, respectively. Faster decay, a smaller learning rate, and reduced replay capacity yielded training means of −200 for both methods, as did all five DDQN variants. Every configuration averaged −200 in greedy validation, giving both baselines the tie-break.

## Experimental limitations

Each configuration used one training run. DQN and DDQN used different seeds. Each set of 100 tests varies the starting state for one saved checkpoint. Estimating variability across independently trained agents would require more training runs. The one-setting-at-a-time comparisons describe the observed outcomes around these baselines and seeds. Equal episode budgets produced different environment step and optimizer update counts, so total training times include different amounts of work.

CartPole and Acrobot ran on Windows 11 with an Intel Core i7-1355U and PyTorch 2.15.0. MountainCar ran on arm64 macOS with PyTorch 2.9.1, including a rerun of the original DQN baseline to keep its timing on one machine. All analyzed runs used Gymnasium 1.4.0. The wall-clock comparisons above are within each environment and machine.

## Original sweep evaluation videos

Each recording comes from exactly 100 training episodes and shows a separate greedy demonstration from the selected checkpoint. The CartPole clips show 140 steps for DQN and 14 for DDQN. Both Acrobot clips show 500 steps, and both MountainCar clips show 200 steps.

| Environment | Agent | Budget | Selected setting | Labeled recording |
| --- | --- | --- | --- | --- |
| CartPole-v1 | DQN | 100 episodes | γ 0.95 | [pole angle limit, 140 steps](videos/annotated/original/CartPole-v1-DQN.mp4) |
| CartPole-v1 | DDQN | 100 episodes | LR 0.0005 | [pole angle limit, 14 steps](videos/annotated/original/CartPole-v1-DDQN.mp4) |
| Acrobot-v1 | DQN | 100 episodes | Baseline (validation tie) | [timed out, 500 steps](videos/annotated/original/Acrobot-v1-DQN.mp4) |
| Acrobot-v1 | DDQN | 100 episodes | Baseline (validation tie) | [timed out, 500 steps](videos/annotated/original/Acrobot-v1-DDQN.mp4) |
| MountainCar-v0 | DQN | 100 episodes | Baseline (validation tie) | [timed out, 200 steps](videos/annotated/original/MountainCar-v0-DQN.mp4) |
| MountainCar-v0 | DDQN | 100 episodes | Baseline (validation tie) | [timed out, 200 steps](videos/annotated/original/MountainCar-v0-DDQN.mp4) |

Raw Gymnasium recordings:

| Environment | DQN recording | DDQN recording |
| --- | --- | --- |
| CartPole-v1 | [CartPole DQN MP4](https://raw.githubusercontent.com/YaYaCodess/assignment3-dqn/main/videos/CartPole-v1-DQN/CartPole-v1-DQN-episode-0.mp4) | [CartPole DDQN MP4](https://raw.githubusercontent.com/YaYaCodess/assignment3-dqn/main/videos/CartPole-v1-DDQN/CartPole-v1-DDQN-episode-0.mp4) |
| Acrobot-v1 | [Acrobot DQN MP4](https://raw.githubusercontent.com/YaYaCodess/assignment3-dqn/main/videos/Acrobot-v1-DQN/Acrobot-v1-DQN-episode-0.mp4) | [Acrobot DDQN MP4](https://raw.githubusercontent.com/YaYaCodess/assignment3-dqn/main/videos/Acrobot-v1-DDQN/Acrobot-v1-DDQN-episode-0.mp4) |
| MountainCar-v0 | [MountainCar DQN MP4](https://raw.githubusercontent.com/YaYaCodess/assignment3-dqn/main/videos/MountainCar-v0-DQN/MountainCar-v0-DQN-episode-0.mp4) | [MountainCar DDQN MP4](https://raw.githubusercontent.com/YaYaCodess/assignment3-dqn/main/videos/MountainCar-v0-DDQN/MountainCar-v0-DDQN-episode-0.mp4) |

## Saved results

Weights & Biases tracked per-episode training returns, exploration, losses, validation summaries, and final tests. The [offline W&B chart bundle](results/wandb-charts.zip) contains 15 native charts and their data. The [setup instructions](README.md#weights--biases) describe how to publish those charts from the saved data.

The trial and test records are in [experiments.json](results/experiments.json), [evaluations.json](results/evaluations.json), [trials.csv](results/trials.csv), and [test_episodes.csv](results/test_episodes.csv). The recovered CartPole and Acrobot test records omit `terminated` and `truncated`, which appear as blank CSV cells. Returns, step counts and timings are available for all 600 final test episodes.

To regenerate the report figures, install Matplotlib and run `python plot_report.py`.
