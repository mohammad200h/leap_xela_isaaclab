"""Plot recorded vs simulated joint angles: Isaac Lab hand with the fitted values, one trial per finger.

    uv run python scripts/sysid/plot_replay.py --result logs/sysid/<time>/identified_actuator.json
    uv run python scripts/sysid/plot_replay.py --result ... --also_mjcf --trial 2 --show

1. Pick one recorded trial per finger (--trial picks which of that finger's trials in --split).
2. Replay them in Isaac Lab (Newton / MJWarp, palm level and facing up) with the fitted values, and
   with the MJCF values too if --also_mjcf (see leap_xela_isaaclab.sysid.isaac_replay).
3. Draw one combined figure, one subplot per joint (rows: fingers, columns: that finger's joints).
   Each subplot shows the recorded angle, the simulated one and the command, from the trial that
   excited that joint's finger, with the RMS error over the whole trial in the title.
4. Draw the same figure zoomed into --zoom (default 20-22 s, inside the fast chirps): at the full
   30 s scale the lines lie on top of each other and errors of a few degrees do not show.
5. Save both as PNG next to the result file (or --out), and open them if --show.

Joints the trial scores (see fitting.scored_joint_weights) carry their RMS in the title; th_ipl is
never scored because its recorded zero is wrong, so its title says so.
"""

import argparse
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--result", type=Path, required=True, help="identified_actuator.json written by fit.py")
parser.add_argument("--split", choices=("train", "validation"), default="validation")
parser.add_argument("--trial", type=int, default=0, help="which of each finger's trials in the split to replay (0 = first)")
parser.add_argument("--also_mjcf", action="store_true", help="also replay with the MJCF values and plot them")
parser.add_argument("--zoom", type=float, nargs=2, default=(20.0, 22.0), metavar=("START", "END"), help="time window (s) of the zoomed figure")
parser.add_argument("--out", type=Path, default=None, help="PNG path of the full figure; default: <result dir>/replay_<split>_trial<N>.png. The zoomed one gets _zoom added")
parser.add_argument("--show", action="store_true", help="open the figure in a window as well")
add_launcher_args(parser)
args_cli = parser.parse_args()

import matplotlib  # noqa: E402

if not args_cli.show:
    # No window wanted: a non-interactive backend also works without a display (e.g. over ssh).
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from leap_xela_isaaclab.sysid.fitting import scored_joint_weights  # noqa: E402
from leap_xela_isaaclab.sysid.hand_model import FINGERS, JOINT_NAMES, UNRELIABLE_JOINTS  # noqa: E402
from leap_xela_isaaclab.sysid.isaac_replay import (  # noqa: E402
    build_sim_and_scene,
    load_parameter_sets,
    replay,
    simulation_cfg,
)
from leap_xela_isaaclab.sysid.recordings import Trial, load_trials, split_train_validation, start_once_tracking  # noqa: E402

# How each line is drawn: label, colour, line style, line width.
LINE_STYLES = {
    "recorded": ("recorded (real hand)", "black", "-", 1.6),
    "fitted": ("Isaac sim, fitted values", "tab:red", "-", 1.2),
    "mjcf": ("Isaac sim, original MJCF values", "tab:blue", "-", 1.0),
    "command": ("command", "grey", "--", 0.8),
}


def pick_trial_per_finger(trials: list[Trial], trial_number: int) -> dict[str, Trial]:
    """``{finger: trial}``: the ``trial_number``-th trial of each finger.

    Raises:
        ValueError: if a finger has no trial with that number in the split.
    """
    picked = {}
    for finger in FINGERS:
        finger_trials = [trial for trial in trials if trial.finger == finger]
        if trial_number >= len(finger_trials):
            raise ValueError(
                f"--trial {trial_number}: finger {finger!r} has only {len(finger_trials)} trials in this split."
            )
        picked[finger] = finger_trials[trial_number]
    return picked


def plot_joint(axis, trial: Trial, joint: str, simulated_by_set: dict[str, np.ndarray]) -> None:
    """One subplot: the joint's recorded, simulated and commanded angle over the trial.

    Args:
        axis: matplotlib axis to draw into.
        trial: the trial that excited this joint's finger.
        joint: joint name.
        simulated_by_set: parameter set name -> (num_samples, 16) simulated angles for this trial.
    """
    column = JOINT_NAMES.index(joint)
    times = trial.times

    # Lines, back to front: command, MJCF sim, fitted sim, recorded.
    lines = {"command": trial.commanded_joint_pos[:, column], "recorded": trial.measured_joint_pos[:, column]}
    lines |= {name: simulated[:, column] for name, simulated in simulated_by_set.items()}
    for name in ("command", "mjcf", "fitted", "recorded"):
        if name in lines:
            label, colour, style, width = LINE_STYLES[name]
            axis.plot(times, lines[name], color=colour, linestyle=style, linewidth=width, label=label)

    # Title: the RMS error of each simulated line, or why the joint is not scored.
    if joint in UNRELIABLE_JOINTS:
        title = f"{joint}  (not scored: recorded zero is wrong)"
    elif scored_joint_weights(trial)[column] == 0:
        title = f"{joint}  (not moved in this trial)"
    else:
        # "mjcf" is the hand with the MJCF's original values (what training uses today).
        short_names = {"fitted": "fitted", "mjcf": "original MJCF"}
        errors = [
            f"{short_names[name]} {np.degrees(np.sqrt(np.mean((simulated[:, column] - trial.measured_joint_pos[:, column]) ** 2))):.2f}°"
            for name, simulated in simulated_by_set.items()
        ]
        title = f"{joint}  RMS " + ", ".join(errors)
    axis.set_title(title, fontsize=9)
    axis.grid(alpha=0.3)


def main() -> None:
    trials = [start_once_tracking(trial) for trial in load_trials()]
    trials = dict(zip(("train", "validation"), split_train_validation(trials), strict=True))[args_cli.split]
    trial_of_finger = pick_trial_per_finger(trials, args_cli.trial)
    all_parameter_sets = load_parameter_sets(args_cli.result)
    set_names = ["fitted", "mjcf"] if args_cli.also_mjcf else ["fitted"]

    # 1-2. Replay: hand index = set_index * 4 + finger_index.
    replay_trials = [trial_of_finger[finger] for _ in set_names for finger in FINGERS]
    replay_sets = [all_parameter_sets[name] for name in set_names for _ in FINGERS]
    sim_cfg = simulation_cfg(args_cli.device)
    with launch_simulation(sim_cfg, args_cli):
        sim, scene = build_sim_and_scene(sim_cfg, num_envs=len(replay_trials))
        simulated = replay(sim, scene, replay_trials, replay_sets)

    # 3-4. The full figure and the zoomed one.
    simulated_by_finger = {
        finger: {
            # Rows past the trial's end are the hand holding its last command: cut them off.
            name: simulated[:len(trial_of_finger[finger].times), set_index * len(FINGERS) + finger_index]
            for set_index, name in enumerate(set_names)
        }
        for finger_index, finger in enumerate(FINGERS)
    }
    full_figure = draw_figure(trial_of_finger, simulated_by_finger, time_window=None)
    zoom_figure = draw_figure(trial_of_finger, simulated_by_finger, time_window=tuple(args_cli.zoom))

    # 5. Save (and show).
    full_path = args_cli.out or args_cli.result.parent / f"replay_{args_cli.split}_trial{args_cli.trial}.png"
    zoom_path = full_path.with_name(f"{full_path.stem}_zoom{full_path.suffix}")
    full_figure.savefig(full_path, dpi=130)
    zoom_figure.savefig(zoom_path, dpi=130)
    print(f"figures saved to {full_path} and {zoom_path}")
    if args_cli.show:
        plt.show()


def draw_figure(
    trial_of_finger: dict[str, Trial],
    simulated_by_finger: dict[str, dict[str, np.ndarray]],
    time_window: tuple[float, float] | None,
):
    """The combined figure: row = finger, column = that finger's joints in JOINT_NAMES order.

    Args:
        trial_of_finger: the trial replayed for each finger.
        simulated_by_finger: finger -> parameter set name -> (num_samples, 16) simulated angles.
        time_window: (start, end) seconds to show, or None for the whole trial.
    """
    joints_of_finger = {finger: [joint for joint in JOINT_NAMES if joint.startswith(f"{finger}_")] for finger in FINGERS}
    num_columns = max(len(joints) for joints in joints_of_finger.values())
    figure, axes = plt.subplots(len(FINGERS), num_columns, figsize=(4.2 * num_columns, 2.9 * len(FINGERS)), squeeze=False)

    for finger_index, finger in enumerate(FINGERS):
        trial = trial_of_finger[finger]
        for joint_index, joint in enumerate(joints_of_finger[finger]):
            axis = axes[finger_index, joint_index]
            plot_joint(axis, trial, joint, simulated_by_finger[finger])
            if time_window is not None:
                zoom_to_window(axis, trial, joint, simulated_by_finger[finger], time_window)
        axes[finger_index, 0].set_ylabel(f"{finger}: angle (rad)\n{trial.name.removeprefix('sysid_')}", fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("time (s)")

    # Title on top, the legend in its own row just under it.
    window_text = "" if time_window is None else f", {time_window[0]:g}-{time_window[1]:g} s"
    figure.suptitle(f"{args_cli.split} trials{window_text}: Isaac Lab (Newton) replay vs real hand", y=0.995)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=len(labels), frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    return figure


def zoom_to_window(axis, trial: Trial, joint: str, simulated_by_set: dict[str, np.ndarray], time_window: tuple[float, float]) -> None:
    """Limit the axis to ``time_window`` and fit the y range to what is visible there.

    Matplotlib keeps the y range of the whole trial when only the x range changes, which would
    leave the zoomed lines flat.
    """
    start, end = time_window
    visible = (trial.times >= start) & (trial.times <= end)
    if not visible.any():
        # This trial is shorter than the window (rf trials are trimmed); leave the subplot unzoomed.
        return
    column = JOINT_NAMES.index(joint)
    visible_values = [trial.measured_joint_pos[visible, column], trial.commanded_joint_pos[visible, column]]
    visible_values += [simulated[visible, column] for simulated in simulated_by_set.values()]
    low, high = np.min(np.concatenate(visible_values)), np.max(np.concatenate(visible_values))
    margin = 0.05 * max(high - low, 1e-3)
    axis.set_xlim(start, end)
    axis.set_ylim(low - margin, high + margin)


if __name__ == "__main__":
    main()
