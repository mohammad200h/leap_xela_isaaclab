"""Watch a recorded trial replayed in Isaac Lab: the hands move in a 3D viewer while a matplotlib window
scrolls the joint angles live.

    CUDA_VISIBLE_DEVICES=1 uv run python scripts/sysid/live_replay.py \\
        --result logs/sysid/<time>/identified_actuator.json --finger rf --also_mjcf

Hands in the viewer (Isaac Lab places them on a grid 0.5 m apart; the console prints where each one is):

- "recorded": not simulated; put at the real hand's measured pose at every sample (60 Hz);
- "fitted": simulated with the fitted values;
- "original MJCF" (with --also_mjcf): simulated with the MJCF's original values, i.e. what training uses today.

All hands get the same trial's commands. The plot window shows the finger's four joints: recorded
(black), each simulated hand, and the command (grey dashed), over the last --history_s seconds.

1. Pick the trial (--finger, --split, --trial) and load the parameter sets.
2. Start the viewer (newton_gl unless --visualizer says otherwise) and spawn the hands.
3. Open the plot window.
4. Replay sample by sample, paced to --speed x real time; redraw the plot every --plot_every samples.
5. At the end, start over if --loop, else keep both windows open until the plot window is closed.
"""

import argparse
import time
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--result", type=Path, required=True, help="identified_actuator.json written by fit.py")
parser.add_argument("--finger", choices=("if", "mf", "rf", "th"), default="if", help="replay a trial that excites this finger")
parser.add_argument("--split", choices=("train", "validation"), default="validation")
parser.add_argument("--trial", type=int, default=0, help="which of the finger's trials in the split (0 = first)")
parser.add_argument("--also_mjcf", action="store_true", help="add a hand simulated with the original MJCF values")
parser.add_argument("--speed", type=float, default=1.0, help="playback speed, x real time (0.25 = 4x slower)")
parser.add_argument("--history_s", type=float, default=4.0, help="seconds of history shown in the plot")
parser.add_argument("--plot_every", type=int, default=3, help="redraw the plot every N samples (60 Hz samples)")
parser.add_argument("--loop", action="store_true", help="start over when the trial ends")
add_launcher_args(parser)
# A viewer window is the point of this script: open Newton's OpenGL viewer unless told otherwise.
parser.set_defaults(visualizer="newton_gl")
args_cli = parser.parse_args()

import matplotlib  # noqa: E402

# An interactive backend that is installed here (Qt is not); the window updates while the sim runs.
matplotlib.use("TkAgg")
import numpy as np  # noqa: E402

from leap_xela_isaaclab.sysid.isaac_replay import (  # noqa: E402
    ReplaySession,
    build_sim_and_scene,
    load_parameter_sets,
    simulation_cfg,
)
from leap_xela_isaaclab.sysid.live_plot import DISPLAY_NAMES, SAMPLE_PERIOD_S, LivePlot  # noqa: E402
from leap_xela_isaaclab.sysid.recordings import pick_trial  # noqa: E402


def run_once(session: ReplaySession, live_plot: LivePlot) -> bool:
    """Replay the trial once, paced to --speed x real time. Returns False if a window was closed."""
    session.restart()
    live_plot.reset()
    wall_start = time.monotonic()
    for sample in range(session.num_samples):
        if not (session.sim.is_running() and live_plot.is_open()):
            return False
        live_plot.add_sample(session.step_sample())
        if sample % args_cli.plot_every == 0:
            live_plot.redraw()

        # Wait until this sample is due in wall-clock time (no waiting if the sim runs slower).
        due = wall_start + (sample + 1) * SAMPLE_PERIOD_S / args_cli.speed
        time.sleep(max(0.0, due - time.monotonic()))
    live_plot.redraw()
    return True


def main() -> None:
    # 1. Trial and parameter sets; the hands in order.
    trial = pick_trial(args_cli.finger, args_cli.split, args_cli.trial)
    parameter_sets = load_parameter_sets(args_cli.result)
    hand_names = ["recorded", "fitted"] + (["mjcf"] if args_cli.also_mjcf else [])
    # The playback hand still needs a parameter set for the physics between samples; any will do.
    hand_parameter_sets = [parameter_sets["fitted" if name == "recorded" else name] for name in hand_names]

    # 2. Viewer and hands.
    sim_cfg = simulation_cfg(args_cli.device)
    with launch_simulation(sim_cfg, args_cli):
        sim, scene = build_sim_and_scene(sim_cfg, num_envs=len(hand_names))
        origins = scene.env_origins.cpu().numpy()
        for name, origin in zip(hand_names, origins, strict=True):
            print(f"hand '{DISPLAY_NAMES[name]}' at x={origin[0]:+.2f} m, y={origin[1]:+.2f} m")
        # Look down at the middle of the grid from high up, so no hand hides another. The fingers
        # point along +x, so the hands' centre is ~0.12 m ahead of their origins.
        centre = origins.mean(axis=0) + np.array([0.12, 0.0, 0.0])
        sim.set_camera_view(eye=tuple(centre + np.array([-0.15, -0.55, 0.95])), target=tuple(centre))

        session = ReplaySession(sim, scene, [trial] * len(hand_names), hand_parameter_sets, playback_hands=[0])

        # 3-5. Plot window and replay.
        title = f"Isaac Lab: {trial.name.removeprefix('sysid_')}  ({args_cli.split})"
        live_plot = LivePlot(trial, args_cli.finger, hand_names, args_cli.history_s, title)
        while run_once(session, live_plot) and args_cli.loop:
            pass
        if live_plot.is_open():
            print("replay finished; close the plot window to exit")
            live_plot.keep_open()


if __name__ == "__main__":
    main()
