# Assignment 3 · DQN and Double DQN

This project compares DQN and Double DQN on CartPole-v1, Acrobot-v1, and
MountainCar-v0. For each environment and algorithm, it evaluates a baseline
and five one-factor variants. It selects a configuration by mean validation
return, tests the selected agent for 100 greedy episodes, and records one
episode with Gymnasium’s `RecordVideo`.

## Setup

Use Python 3.10 or newer. Create a virtual environment and install the
dependencies from this folder.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`.

## Reproduce the experiments

```sh
python run_experiments.py --wandb-mode offline
```

The defaults are 100 training episodes and 10 validation episodes per
configuration, and 100 final test episodes per selected agent. A full run
produces 36 training trials and six final evaluations. Ties in validation
return go to the first listed configuration, starting with the baseline.
Each variant uses the same seed as its environment/algorithm baseline,
and validation and final test use separate seed ranges.

| Setting | Baseline | Comparison |
|---|---:|---:|
| Discount factor | 0.99 | 0.95 |
| Epsilon decay per action | 0.9995 | 0.999 |
| Learning rate | 0.001 | 0.0005 |
| Replay memory capacity | 50,000 | 10,000 |
| Batch size | 64 | 32 |

Add `--resume-offline` to reuse completed offline runs whose settings and
checkpoints match the requested experiment. W&B looks for those runs in
`wandb/`. Use a separate working folder for smoke tests, since a new run writes
its result files, checkpoints, and videos relative to the current directory.

## Weights & Biases

The [chart bundle](results/wandb-charts.zip) contains a W&B offline run with
15 native panels covering training, validation, and final test episodes.
They can be viewed in the W&B workspace after uploading the chart run.
The [report](REPORT.md) includes figures that open directly on GitHub.

Sign in to W&B and publish the charts from the saved data. Use `--entity`
to select a specific W&B team.

```sh
wandb login
python log_wandb_charts.py --wandb-mode online
```

Run `python log_wandb_charts.py` to rebuild the W&B chart bundle and
`python plot_report.py` to rebuild the report figures. Individual runs can be synced
from their local `wandb/offline-run-*` directories. The `wandb_run_id` fields in
`results/experiments.json` identify the records used in the report. To track a
new experiment directly in W&B, authenticate first and run
`python run_experiments.py --wandb-mode online`.

## Results

- [Report](REPORT.md) with the experiment design, figures, and answers.
- [Complete experiment data](results/experiments.json) with configurations,
  training histories, validation summaries, and final tests.
- [Trial summary](results/trials.csv) and [final test episodes](results/test_episodes.csv).
- `results/models/` with checkpoint weights for each trial.
- `videos/` with one brief recording per selected environment/algorithm agent.
- [Team information](team.txt).

Run the agent unit tests with `python -m unittest -v`.

## Fixed-step training and labeled recordings

The [fixed-step results](REPORT.md#fixed-step-training) use a separate fixed-step
protocol. The six saved result files, weights and raw recordings are in
`results/followup/` and `videos/followup/raw/`. To reproduce a run in a
fresh output directory, copy the project with its original results and
without those fixed-step outputs, then run, for example,
`python followup_experiment.py MountainCar-v0 DDQN`.

With FFmpeg and ffprobe on your PATH, rebuild the labeled recordings from
the existing checkpoints and raw MP4s with the commands below. On headless
machines, set `SDL_VIDEODRIVER=dummy` for the Gymnasium renderer.

```sh
python annotate_videos.py original
python annotate_videos.py followup
```
