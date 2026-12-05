# Assignment 3 · DQN and Double DQN

**Feras Ashraf** (4230161) and **Yahia Ayman** (1220293)

View the training configurations, test charts, and evaluation videos together. [Weights & Biases experiment report](https://forge.coreweave.com/wandb/yahia182004-cairo-university/assignment3-dqn-wandb/reports/Assignment-3-DQN-and-Double-DQN--VmlldzoxODM3ODMxMA?accessToken=z6gixnl8ucucyajs0f2k30p53ntih8rgcj17bm1c76risoc20frezmm7lspazrzj)

In the original 36 training runs and 600 held-out test episodes, the selected DQN checkpoint balanced the pole longer than the selected DDQN checkpoint. Both Acrobot and both MountainCar checkpoints reached the step limit in every final test. In a separate fixed-step comparison, both methods reached the Acrobot and MountainCar goals on all 100 held-out starts per checkpoint. The annotated videos show both sets of outcomes. [Fixed-step results](#fixed-step-training) · [Recordings](#evaluation-videos)

## Experimental design

We trained DQN and Double DQN (DDQN) on three Gymnasium environments using PyTorch. Both agents use a Q-network with two 128-unit ReLU layers, Adam, Huber loss, experience replay, and a target network refreshed every 1,000 training steps. DQN uses the maximum target-network value in its update. DDQN chooses the action with the online network and evaluates it with the target network. This separation is intended to reduce the overestimation bias associated with the maximization step. [Van Hasselt et al., 2016](https://arxiv.org/abs/1509.06461)

Each environment and algorithm had a baseline and five configurations that each changed one setting. Each trial trained for 100 episodes with an evolving epsilon-greedy policy. The agent chose a random action with probability epsilon, which decayed per training step to a floor of 0.05, and otherwise chose the action with the highest online Q-value. Within each environment and algorithm, the six configurations shared training and validation reset seeds. We chose the highest mean return across 10 episodes in which the final network acted greedily, using trial order to break ties. We then loaded each selected checkpoint for 100 greedy test episodes on held-out reset seeds and a separate recorded demonstration.

Training time covers the selected trial through its last training episode. The test timer starts after each reset and covers the model and environment steps in an unrendered evaluation. The test figures show both episode length in steps and wall-clock duration. System load can affect duration even when the episode length is fixed.

## Final test results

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

## Fixed-step training

Both methods received the same training-step budget and the same reset-seed sequence within each environment. We evaluated both every 5,000 steps on 10 fixed greedy validation starts, kept the earliest checkpoint with the highest mean, then tested once on 100 separate starts. We also re-tested the two original selected checkpoints on those same 100 starts. The single demonstration uses a third seed range. The original study and its six final evaluations appear above.

| Environment | Method | Selected step / budget | Original on paired starts | Fixed-step return (mean ± SD) | Target or cap / 100 | Demo steps and outcome |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| CartPole-v1 | DQN | 40,000 / 40,000 | 141.57 | 297.70 ± 92.91 | 4 | 237 · balance lost |
| CartPole-v1 | DDQN | 5,000 / 40,000 | 22.83 | 203.38 ± 47.59 | 0 | 162 · balance lost |
| Acrobot-v1 | DQN | 75,000 / 80,000 | −500.00 | −83.01 ± 12.41 | 100 | 75 · goal reached |
| Acrobot-v1 | DDQN | 60,000 / 80,000 | −500.00 | −80.32 ± 10.31 | 100 | 77 · goal reached |
| MountainCar-v0 | DQN | 85,000 / 100,000 | −200.00 | −105.61 ± 9.67 | 100 | 88 · goal reached |
| MountainCar-v0 | DDQN | 95,000 / 100,000 | −200.00 | −102.19 ± 5.38 | 100 | 102 · goal reached |

CartPole counts episodes lasting 500 steps. Acrobot and MountainCar count goal terminations. Acrobot gives zero on the goal transition, so a 77-step successful episode returns −76. All validation, test and demo returns use Gymnasium’s original rewards.

CartPole DQN averaged 94.32 more steps than DDQN in the paired tests. On Acrobot and MountainCar, both methods reached the goal on every test start. DDQN needed 2.69 fewer steps on average for Acrobot and 3.42 fewer for MountainCar. One demonstration can reverse that ordering. On the shared MountainCar demonstration start, DQN reached the flag in 88 steps and DDQN in 102.

We used learning rate 0.0005, epsilon decay 0.9999 per training step, target refresh every 500 steps and the original baseline settings for the other hyperparameters. Training seeds were 6042 (CartPole), 7042 (Acrobot) and 8042 (MountainCar). Validation, test and demonstration seed ranges start at the training seed plus 100,000, 300,000 and 500,000, respectively. The two methods used the same initial seed within each environment. Their actions and subsequent training trajectories can diverge.

CartPole and Acrobot trained on native rewards and observations. Only the fixed-step MountainCar configuration used scaled inputs `((x + 0.3)/0.9, v/0.07)` and a training reward of `r + 100 × goal + 25 × (0.99 × Φ(next) − Φ(current))`, where `Φ(x,v) = 1 + sin(3x) + 600v²` and terminal potential is zero. The goal bonus and momentum signal changed the training objective for both agents. Step budget, exploration, checkpoint selection and other settings also changed, so this comparison cannot identify which change caused the improvement.

**What the code review found.** DDQN uses the online network to choose the next action and the target network to score it. The training loop ends an episode on termination or truncation and masks bootstrapping only on true termination. Reloading the original checkpoints reproduced their recorded returns. We fixed a separate counter issue where a greedy evaluation advanced the training exploration schedule. The original runner validated after training ended. The fix matters when validation is interleaved with training, as in this fixed-step experiment.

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

Each original configuration used one training run. DQN and DDQN used different seeds in the original study. The fixed-step experiment paired seeds and step budgets, with one training run per method and environment. Neither study estimates variation across training seeds. Each set of 100 tests varies the starting state for one saved checkpoint. Estimating variability across independently trained agents would require more training runs. The one-setting-at-a-time comparisons describe the observed outcomes around these baselines and seeds. Equal episode budgets produced different environment step and optimizer update counts, so total training times include different amounts of work.

CartPole and Acrobot ran on Windows 11 with an Intel Core i7-1355U and PyTorch 2.15.0. MountainCar ran on arm64 macOS with PyTorch 2.9.1, including a rerun of the original DQN baseline to keep its timing on one machine. All analyzed runs used Gymnasium 1.4.0. The original wall-clock comparisons above are within each environment and machine. The fixed-step experiment ran on arm64 macOS and its table reports steps and native returns.

## Evaluation videos

Each clip shows one complete greedy episode. The labels give the checkpoint, reset seed, current step, last action, native return and end reason. Short CartPole clips use labeled slow playback. The final pose is held for two seconds. The original videos retain their native Gymnasium frames, with telemetry reconstructed from the saved network at the recorded reset seed. Frame labels follow MoviePy’s sampling, including repeated frames.

The 100-episode baseline uses γ 0.99, LR 0.001, ε decay 0.9995, replay capacity 50,000, batch size 64 and target refresh every 1,000 steps. CartPole changes only the setting shown. On Acrobot and MountainCar, all six settings tied at the time limit in greedy validation. The fixed-step configurations use γ 0.99, LR 0.0005, ε decay 0.9999, replay capacity 50,000, batch size 64 and target refresh every 500 steps. Both fixed-step MountainCar agents also used scaled observations and shaped training rewards.

| Environment | Agent | Training / checkpoint | Configuration | Recorded episode |
| --- | --- | --- | --- | --- |
| CartPole-v1 | DQN | 100 episodes | γ 0.95 | [pole angle limit, 140 steps](videos/annotated/original/CartPole-v1-DQN.mp4) |
| CartPole-v1 | DQN | 40,000-step checkpoint | LR 0.0005, ε decay 0.9999 | [cart position limit, 237 steps](videos/annotated/followup/CartPole-v1-DQN.mp4) |
| CartPole-v1 | DDQN | 100 episodes | LR 0.0005 | [pole angle limit, 14 steps](videos/annotated/original/CartPole-v1-DDQN.mp4) |
| CartPole-v1 | DDQN | 5,000-step checkpoint | LR 0.0005, ε decay 0.9999 | [cart position limit, 162 steps](videos/annotated/followup/CartPole-v1-DDQN.mp4) |
| Acrobot-v1 | DQN | 100 episodes | Baseline (validation tie) | [timed out, 500 steps](videos/annotated/original/Acrobot-v1-DQN.mp4) |
| Acrobot-v1 | DQN | 75,000-step checkpoint | LR 0.0005, ε decay 0.9999 | [goal reached, 75 steps](videos/annotated/followup/Acrobot-v1-DQN.mp4) |
| Acrobot-v1 | DDQN | 100 episodes | Baseline (validation tie) | [timed out, 500 steps](videos/annotated/original/Acrobot-v1-DDQN.mp4) |
| Acrobot-v1 | DDQN | 60,000-step checkpoint | LR 0.0005, ε decay 0.9999 | [goal reached, 77 steps](videos/annotated/followup/Acrobot-v1-DDQN.mp4) |
| MountainCar-v0 | DQN | 100 episodes | Baseline (validation tie) | [timed out, 200 steps](videos/annotated/original/MountainCar-v0-DQN.mp4) |
| MountainCar-v0 | DQN | 85,000-step checkpoint | LR 0.0005, ε decay 0.9999, shaped reward | [goal reached, 88 steps](videos/annotated/followup/MountainCar-v0-DQN.mp4) |
| MountainCar-v0 | DDQN | 100 episodes | Baseline (validation tie) | [timed out, 200 steps](videos/annotated/original/MountainCar-v0-DDQN.mp4) |
| MountainCar-v0 | DDQN | 95,000-step checkpoint | LR 0.0005, ε decay 0.9999, shaped reward | [goal reached, 102 steps](videos/annotated/followup/MountainCar-v0-DDQN.mp4) |

The six direct links below open the original unannotated MP4s.

| Environment | DQN recording | DDQN recording |
| --- | --- | --- |
| CartPole-v1 | [CartPole DQN MP4](https://raw.githubusercontent.com/YaYaCodess/assignment3-dqn/main/videos/CartPole-v1-DQN/CartPole-v1-DQN-episode-0.mp4) | [CartPole DDQN MP4](https://raw.githubusercontent.com/YaYaCodess/assignment3-dqn/main/videos/CartPole-v1-DDQN/CartPole-v1-DDQN-episode-0.mp4) |
| Acrobot-v1 | [Acrobot DQN MP4](https://raw.githubusercontent.com/YaYaCodess/assignment3-dqn/main/videos/Acrobot-v1-DQN/Acrobot-v1-DQN-episode-0.mp4) | [Acrobot DDQN MP4](https://raw.githubusercontent.com/YaYaCodess/assignment3-dqn/main/videos/Acrobot-v1-DDQN/Acrobot-v1-DDQN-episode-0.mp4) |
| MountainCar-v0 | [MountainCar DQN MP4](https://raw.githubusercontent.com/YaYaCodess/assignment3-dqn/main/videos/MountainCar-v0-DQN/MountainCar-v0-DQN-episode-0.mp4) | [MountainCar DDQN MP4](https://raw.githubusercontent.com/YaYaCodess/assignment3-dqn/main/videos/MountainCar-v0-DDQN/MountainCar-v0-DDQN-episode-0.mp4) |

## Saved results

Weights & Biases tracked per-episode training returns, exploration, losses, validation summaries, and final tests. The [offline W&B chart bundle](results/wandb-charts.zip) contains 15 native charts and their data. The [setup instructions](README.md#weights--biases) describe how to publish those charts from the saved data.

The trial and test records are in [experiments.json](results/experiments.json), [evaluations.json](results/evaluations.json), [trials.csv](results/trials.csv), and [test_episodes.csv](results/test_episodes.csv). The recovered CartPole and Acrobot test records omit `terminated` and `truncated`, which appear as blank CSV cells. Returns, step counts and timings are available for all 600 final test episodes.

The [six fixed-step result files and weights](results/followup/) include each validation checkpoint’s ten returns, all paired test episodes, model and raw video hashes, package versions and the demonstration outcome. The [fixed-step runner](followup_experiment.py) implements the protocol.

### Reading the W&B charts

| Per environment | Horizontal axis | What each value measures |
| --- | --- | --- |
| DQN training and DDQN training | Training episode 1–100 | One line per variant. Mean exploratory return over the latest ten episodes, using all episodes available at the start. |
| Mean greedy validation return | One bar per original trial | Mean native return from ten frozen-policy episodes. Each chart has 12 bars. |
| Final test episode length and wall-clock duration | Test episode 1–100 | One series for each original selected checkpoint. Length is in steps and time is in seconds. The summary table converts seconds to milliseconds. |
| Fixed-step greedy validation return | Training environment steps | Two lines, each showing the mean over the same ten validation starts at every 5,000-step checkpoint. |

The original charts include 3,600 rolling training returns, 36 validation means, 600 episode lengths and 600 durations. Both original test-length curves coincide at 500 on Acrobot and 200 on MountainCar. Their separate wall-clock curves still vary. The three fixed-step charts contain 88 validation means across the six training runs.

To regenerate the report figures, install Matplotlib and run `python plot_report.py`.
