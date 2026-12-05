"""Add verified checkpoint telemetry to Gymnasium RecordVideo frames (requires FFmpeg)."""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import gymnasium as gym
from moviepy import ImageSequenceClip
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from dqn import AgentConfig
from followup_experiment import OUT, make_env
from run_experiments import create_agent

ACTIONS = {
    "CartPole-v1": ("Push left", "Push right"),
    "Acrobot-v1": ("Torque -1", "Zero torque", "Torque +1"),
    "MountainCar-v0": ("Push left", "Coast", "Push right"),
}
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts/ttf"
TITLE = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 29)
VALUE = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 25)
BODY = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), 17)
SMALL = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), 14)


def observation_text(env_id, state):
    if env_id == "CartPole-v1":
        return f"Pole angle {math.degrees(state[2]):+.1f}°   |   Cart {state[0]:+.2f} m"
    if env_id == "Acrobot-v1":
        theta1, theta2 = state[:2]
        height = -math.cos(theta1) - math.cos(theta1 + theta2)
        return f"Tip height {height:+.2f}   |   Goal above +1.00"
    return f"Position {state[0]:+.3f}   |   Goal +0.500"


def end_text(env_id, terminated, truncated):
    if terminated and env_id == "CartPole-v1":
        return "Balance lost"
    if terminated:
        return "Goal reached"
    if truncated and env_id == "CartPole-v1":
        return "Balanced to the 500-step limit"
    return "Time limit reached before goal"


def compose(scene, name, subtitle, speed, step, cap, total, action, info, status):
    frame = Image.new("RGB", (800, 600), "white")
    draw = ImageDraw.Draw(frame)
    draw.rectangle((0, 0, 800, 77), fill="#15283a")
    draw.text((22, 8), name, font=TITLE, fill="white")
    draw.text((22, 49), subtitle, font=BODY, fill="#d6e2eb")
    draw.text(
        (776, 18), f"{float(speed):g}× speed", font=BODY, fill="white", anchor="ra"
    )
    scene.thumbnail((760, 344), Image.Resampling.LANCZOS)
    frame.paste(scene, ((800 - scene.width) // 2, 82 + (344 - scene.height) // 2))
    draw.rectangle((0, 430, 800, 600), fill="#eef3f6")
    draw.rectangle((0, 430, int(800 * step / cap), 434), fill="#24718d")
    for x, label, value in [
        (22, "STEP / LIMIT", f"{step} / {cap}"),
        (300, "RETURN", str(int(total))),
        (540, "LAST ACTION", action),
    ]:
        draw.text((x, 447), label, font=SMALL, fill="#365366")
        draw.text((x, 468), value, font=VALUE, fill="#15283a")
    draw.text((22, 515), info, font=BODY, fill="#223e4f")
    draw.text((22, 550), status, font=VALUE, fill="#134c5c")
    return frame.tobytes()


def source_steps(count, fps):
    # Gymnasium uses MoviePy's ImageSequenceClip to encode RecordVideo.
    # Decode a numbered timeline through the same sampler, including repeated frames.
    labels = [np.array([[[i, 0, 0]]], dtype=np.int32) for i in range(count)]
    with ImageSequenceClip(labels, fps=fps, with_mask=False) as clip:
        return [int(frame[0, 0, 0]) for frame in clip.iter_frames(fps=fps, logger=None)]


def verify_pose(source_frame, replay_frame, env_id):
    recorded = np.asarray(source_frame).astype(np.int16)
    reference = replay_frame.astype(np.int16)
    if env_id == "Acrobot-v1":
        # The cyan links isolate the moving arm from the background and goal line.
        # Chroma subsampling in the archived MP4 shifts a few edge pixels.
        def arm(frame):
            red, green, blue = frame.transpose(2, 0, 1)
            return (green - red > 65) & (blue - red > 65)

        a, b = arm(recorded), arm(reference)
        overlap = np.count_nonzero(a & b) / np.count_nonzero(a | b)
        if overlap < 0.90:
            raise ValueError(
                f"Acrobot arm overlap with checkpoint replay is {overlap:.3f}"
            )
    else:
        foreground = (recorded.min(2) < 210) | (reference.min(2) < 210)
        error = np.abs(recorded - reference)[foreground].mean()
        if error > 20:
            raise ValueError(f"{env_id} foreground differs from replay by {error:.2f}")


def annotate(evaluation, trial, study, followup=None):
    env_id, algo = evaluation["environment"], evaluation["algorithm"]
    name = f"{env_id}-{algo}"
    if study == "original":
        source = Path(evaluation["video_path"])
        model = trial["model_path"]
        config = AgentConfig(**trial["config"])
        seed = evaluation["seed"] + 200_000
        subtitle = f"100 episodes  ·  γ {config.gamma}  ·  LR {config.learning_rate:g}  ·  ε decay {config.epsilon_decay}  ·  seed {seed}"
        env = gym.make(env_id, render_mode="rgb_array")
    else:
        source = Path(followup["video_path"])
        model = followup["model_path"]
        config = AgentConfig(**followup["config"])
        seed = followup["video_seed"]
        reward_label = "shaped" if env_id == "MountainCar-v0" else "native"
        subtitle = f"{followup['best_step']:,} steps  ·  LR {config.learning_rate:g}  ·  ε decay {config.epsilon_decay}  ·  {reward_label} reward  ·  seed {seed}"
        env = make_env(env_id, "rgb_array")
    dest = Path("videos/annotated") / study / f"{name}.mp4"
    annotate_recording(
        env_id,
        name,
        study,
        subtitle,
        env,
        source,
        model,
        config,
        seed,
        dest,
        followup["demo"] if followup is not None else None,
    )


def annotate_recording(
    env_id, name, study, subtitle, env, source, model, config, seed, dest, demo
):
    algo = name.rsplit("-", 1)[1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,nb_frames,r_frame_rate",
                "-of",
                "json",
                str(source),
            ]
        )
    )["streams"][0]
    width, height, count = (int(probe[k]) for k in ("width", "height", "nb_frames"))
    speed = (
        Fraction(1, 10)
        if count <= 30
        else Fraction(1, 2) if env_id == "CartPole-v1" and count < 201 else Fraction(1)
    )
    fps = Fraction(probe["r_frame_rate"]) * speed
    decoder = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(source),
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    with TemporaryDirectory(dir=dest.parent) as scratch:
        staged = Path(scratch) / dest.name
        encoder = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-s",
            "800x600",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(staged),
        ]
        cap = env.spec.max_episode_steps
        expected_steps = count - 1 if demo is None else demo["steps"]
        timeline = source_steps(
            expected_steps + 1, float(Fraction(probe["r_frame_rate"]))
        )
        assert len(timeline) == count
        with env, subprocess.Popen(
            decoder, stdout=subprocess.PIPE
        ) as dec, subprocess.Popen(encoder, stdin=subprocess.PIPE) as enc:
            agent = create_agent(
                algo, env.observation_space.shape[0], env.action_space.n, config
            )
            agent.load(model)
            state, _ = env.reset(seed=seed)
            total, action, ended = 0.0, "Reset", False
            step = 0
            for i, source_step in enumerate(timeline):
                while step < source_step:
                    assert not ended, (name, i)
                    step += 1
                    choice = agent.select_action(state, explore=False)
                    state, reward, term, trunc, _ = env.step(choice)
                    total += reward
                    action = ACTIONS[env_id][choice]
                    ended = term or trunc
                raw = dec.stdout.read(width * height * 3)
                if len(raw) != width * height * 3:
                    raise ValueError(f"Missing source frame {i} in {source}")
                scene = Image.frombytes("RGB", (width, height), raw)
                verify_pose(scene, env.render(), env_id)
                status = end_text(env_id, term, trunc) if ended else "Greedy policy"
                frame = compose(
                    scene,
                    f"{env_id}  ·  {algo}",
                    subtitle,
                    speed,
                    step,
                    cap,
                    total,
                    action,
                    observation_text(env_id, env.unwrapped.state),
                    status,
                )
                enc.stdin.write(frame)
            assert not dec.stdout.read(1)
            if not ended and step == expected_steps - 1:
                # A recording can end on the penultimate pose. Show the verified final
                # transition from the checkpoint replay during the closing hold.
                choice = agent.select_action(state, explore=False)
                state, reward, term, trunc, _ = env.step(choice)
                total += reward
                step += 1
                ended = term or trunc
                status = end_text(env_id, term, trunc)
                frame = compose(
                    Image.fromarray(env.render()),
                    f"{env_id}  ·  {algo}",
                    subtitle,
                    speed,
                    step,
                    cap,
                    total,
                    ACTIONS[env_id][choice],
                    observation_text(env_id, env.unwrapped.state),
                    status,
                )
            assert ended and step == expected_steps
            if demo is not None:
                assert (demo["steps"], demo["reward"]) == (step, total)
                assert (demo["terminated"], demo["truncated"]) == (term, trunc)
            for _ in range(round(2 * float(fps))):
                enc.stdin.write(frame)
            enc.stdin.close()
            assert enc.wait() == 0 and dec.wait() == 0
            staged.replace(dest)
            print(
                name,
                study,
                "steps",
                step,
                "return",
                total,
                "end",
                status,
                flush=True,
            )


def annotate_100_episodes():
    from train_100_episodes import OUTPUT, SEEDS, make_env as make_budget_env

    for env_id, seed in SEEDS.items():
        for algo in ("DQN", "DDQN"):
            name = f"{env_id}-{algo}"
            directory = OUTPUT / f"{name}-seed{seed}"
            run = json.loads((directory / "result.json").read_text())
            config = AgentConfig(**run["config"])
            subtitle = (
                f"Episode 100 · γ {config.gamma} · LR {config.learning_rate:g} "
                f"· ε decay {config.epsilon_decay} · seed {run['video_seed']}"
            )
            annotate_recording(
                env_id,
                name,
                "episode 100",
                subtitle,
                make_budget_env(env_id, "rgb_array"),
                directory / run["video_file"],
                directory / run["checkpoint_file"],
                config,
                run["video_seed"],
                Path("videos/annotated/trained_100_episodes") / f"{name}.mp4",
                run["demo"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("original", "followup", "episode100"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.study == "episode100":
        annotate_100_episodes()
        raise SystemExit
    data = json.loads(Path("results/experiments.json").read_text())
    for e in data["evaluations"]:
        t = next(
            t
            for t in data["trials"]
            if (t["environment"], t["algorithm"], t["variant"])
            == (e["environment"], e["algorithm"], e["selected_variant"])
        )
        followup = (
            json.loads((OUT / f"{e['environment']}-{e['algorithm']}.json").read_text())
            if args.study == "followup"
            else None
        )
        annotate(e, t, args.study, followup)
