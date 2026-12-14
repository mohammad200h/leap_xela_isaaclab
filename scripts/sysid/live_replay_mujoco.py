"""Watch a recorded trial replayed in MuJoCo, the simulator the fit ran in: the hands move in MuJoCo's
viewer while a matplotlib window scrolls the joint angles live. The MuJoCo twin of live_replay.py.

    uv run python scripts/sysid/live_replay_mujoco.py \\
        --result logs/sysid/<time>/identified_actuator.json --finger rf --also_mjcf

No GPU needed. Hands in the viewer, in a row along +y (0.3 m apart), in this order:

- "recorded": not simulated; put at the real hand's measured pose at every sample (60 Hz);
- "fitted": the fitted values (the same model fit.py scored);
- "original MJCF" (with --also_mjcf): the MJCF's original values, i.e. what training uses today.

All hands are the levelled sysid hand (hand_model.load_level_hand_spec) with the training physics
(1/240 s steps, implicitfast), get the same commands, held for 4 physics steps per 60 Hz sample and
delayed by their parameter set's delay.

1. Pick the trial (--finger, --split, --trial); read the fitted multipliers from --result.
2. Build one MuJoCo model holding all hands, each with its own parameter values.
3. Open the viewer and the plot window.
4. Replay sample by sample, paced to --speed x real time; redraw the plot every --plot_every samples.
5. At the end, start over if --loop, else keep the plot open until it is closed.
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

# An interactive backend that is installed here (Qt is not); the window updates while the sim runs.
matplotlib.use("TkAgg")

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402
from mujoco import sysid  # noqa: E402

from leap_xela_isaaclab.sysid.hand_model import (  # noqa: E402
    JOINT_NAMES,
    actuator_name,
    load_level_hand_spec,
    match_training_physics,
)
from leap_xela_isaaclab.sysid.live_plot import DISPLAY_NAMES, SAMPLE_PERIOD_S, LivePlot  # noqa: E402
from leap_xela_isaaclab.sysid.parameters import NOMINAL_DELAY_S, build_parameters, read_nominal_hand  # noqa: E402
from leap_xela_isaaclab.sysid.recordings import Trial, pick_trial  # noqa: E402

HAND_SPACING_M = 0.3
"""Distance between neighbouring hands along +y; a hand is ~0.12 m wide, so they never touch."""

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--result", type=Path, required=True, help="identified_actuator.json written by fit.py")
parser.add_argument("--finger", choices=("if", "mf", "rf", "th"), default="if", help="replay a trial that excites this finger")
parser.add_argument("--split", choices=("train", "validation"), default="validation")
parser.add_argument("--trial", type=int, default=0, help="which of the finger's trials in the split (0 = first)")
parser.add_argument("--also_mjcf", action="store_true", help="add a hand with the original MJCF values")
parser.add_argument("--speed", type=float, default=1.0, help="playback speed, x real time (0.25 = 4x slower)")
parser.add_argument("--history_s", type=float, default=4.0, help="seconds of history shown in the plot")
parser.add_argument("--plot_every", type=int, default=3, help="redraw the plot every N samples (60 Hz samples)")
parser.add_argument("--loop", action="store_true", help="start over when the trial ends")
args_cli = parser.parse_args()


def hand_spec(fitted_multipliers: dict[str, float] | None) -> mujoco.MjSpec:
    """The levelled hand, with the fitted multipliers written in (or the MJCF values if None)."""
    spec = load_level_hand_spec(keep_visuals=True)
    if fitted_multipliers is not None:
        parameters = build_parameters(read_nominal_hand(spec))
        for name, value in fitted_multipliers.items():
            parameters[name].value[:] = value
        sysid.apply_param_modifiers_spec(parameters, spec)
    return spec


def build_world(hands: dict[str, dict[str, float] | None]) -> mujoco.MjModel:
    """One model with every hand in a row along +y; hand ``name``'s joints and actuators are
    prefixed ``<name>_``.

    Args:
        hands: hand name -> fitted multipliers for that hand, or None for the MJCF values.
    """
    world = mujoco.MjSpec()
    # The options of the world spec are the ones that count after attaching.
    match_training_physics(world)
    world.worldbody.add_light(pos=[0.1, 0.3, 1.5], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    # A floor under the hands for orientation only: contype = conaffinity = 0, so nothing touches it.
    world.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.0, 1.0, 0.01], pos=[0.1, 0.3, -0.12],
        rgba=[0.55, 0.6, 0.65, 1.0], contype=0, conaffinity=0,
    )
    for hand_index, (name, multipliers) in enumerate(hands.items()):
        frame = world.worldbody.add_frame(pos=[0.0, HAND_SPACING_M * hand_index, 0.0])
        world.attach(hand_spec(multipliers), prefix=f"{name}_", frame=frame)
    return world.compile()


class MujocoReplay:
    """Replays one trial on every hand of the world model, one recorded sample at a time.

    The "recorded" hand (if present) is not simulated: before each sample it is put at the trial's
    measured pose and velocity. Physics still runs on it between samples, so between sample instants
    it drifts slightly.
    """

    def __init__(self, model: mujoco.MjModel, trial: Trial, hand_names: list[str], delays_s: dict[str, float]):
        self.model, self.trial, self.hand_names = model, trial, hand_names
        self.data = mujoco.MjData(model)
        self.num_samples = len(trial.times)
        self.steps_per_sample = int(round(SAMPLE_PERIOD_S / model.opt.timestep))

        # Addresses of each hand's joints (qpos / qvel) and actuators, in JOINT_NAMES order.
        self.qpos_address = {
            name: np.array([model.joint(f"{name}_{joint}").qposadr[0] for joint in JOINT_NAMES]) for name in hand_names
        }
        self.qvel_address = {
            name: np.array([model.joint(f"{name}_{joint}").dofadr[0] for joint in JOINT_NAMES]) for name in hand_names
        }
        self.actuator_ids = {
            name: np.array([model.actuator(f"{name}_{actuator_name(joint)}").id for joint in JOINT_NAMES]) for name in hand_names
        }
        self.delay_steps = {name: int(round(delays_s[name] / model.opt.timestep)) for name in hand_names}
        self.restart()

    def restart(self) -> None:
        """Every hand at the trial's first measured pose and velocity, ready for sample 0."""
        mujoco.mj_resetData(self.model, self.data)
        for name in self.hand_names:
            self.data.qpos[self.qpos_address[name]] = self.trial.measured_joint_pos[0]
            self.data.qvel[self.qvel_address[name]] = self.trial.measured_joint_vel[0]
        mujoco.mj_forward(self.model, self.data)
        self.next_sample = 0

    def step_sample(self) -> np.ndarray:
        """Read every hand's joint angles at the current sample, then advance to the next one.

        Returns:
            (num_hands, 16) joint angles in JOINT_NAMES order, hands in ``hand_names`` order.
        """
        sample = self.next_sample

        # The recorded hand jumps to the measured pose of this sample.
        if "recorded" in self.hand_names:
            self.data.qpos[self.qpos_address["recorded"]] = self.trial.measured_joint_pos[sample]
            self.data.qvel[self.qvel_address["recorded"]] = self.trial.measured_joint_vel[sample]
            mujoco.mj_forward(self.model, self.data)

        joint_pos = np.stack([self.data.qpos[self.qpos_address[name]] for name in self.hand_names])

        # Physics steps up to the next sample; each hand follows its delayed command.
        first_step = sample * self.steps_per_sample
        for step in range(first_step, first_step + self.steps_per_sample):
            for name in self.hand_names:
                command_row = np.clip((step - self.delay_steps[name]) // self.steps_per_sample, 0, self.num_samples - 1)
                self.data.ctrl[self.actuator_ids[name]] = self.trial.commanded_joint_pos[command_row]
            mujoco.mj_step(self.model, self.data)
        self.next_sample += 1
        return joint_pos


def run_once(replay: MujocoReplay, viewer, live_plot: LivePlot) -> bool:
    """Replay the trial once, paced to --speed x real time. Returns False if a window was closed."""
    replay.restart()
    live_plot.reset()
    wall_start = time.monotonic()
    for sample in range(replay.num_samples):
        if not (viewer.is_running() and live_plot.is_open()):
            return False
        live_plot.add_sample(replay.step_sample())
        viewer.sync()
        if sample % args_cli.plot_every == 0:
            live_plot.redraw()

        # Wait until this sample is due in wall-clock time (no waiting if the sim runs slower).
        due = wall_start + (sample + 1) * SAMPLE_PERIOD_S / args_cli.speed
        time.sleep(max(0.0, due - time.monotonic()))
    live_plot.redraw()
    return True


def main() -> None:
    # 1. Trial and parameter values.
    trial = pick_trial(args_cli.finger, args_cli.split, args_cli.trial)
    result = json.loads(args_cli.result.read_text())
    fitted_multipliers = {name: entry["value"] for name, entry in result["fitted_parameters"].items()}
    # The delay is not a model value (it shifts the commands), so it is not written into the spec.
    fitted_delay_s = fitted_multipliers.pop("delay_s")

    # 2. World: recorded (any values: it is not simulated), fitted, and optionally MJCF.
    hands = {"recorded": fitted_multipliers, "fitted": fitted_multipliers}
    delays_s = {"recorded": 0.0, "fitted": fitted_delay_s}
    if args_cli.also_mjcf:
        hands["mjcf"] = None
        delays_s["mjcf"] = NOMINAL_DELAY_S
    hand_names = list(hands)
    model = build_world(hands)
    replay = MujocoReplay(model, trial, hand_names, delays_s)
    for hand_index, name in enumerate(hand_names):
        print(f"hand '{DISPLAY_NAMES[name]}' at y={HAND_SPACING_M * hand_index:+.2f} m")

    # 3-5. Viewer, plot window, replay.
    title = f"MuJoCo: {trial.name.removeprefix('sysid_')}  ({args_cli.split})"
    live_plot = LivePlot(trial, args_cli.finger, hand_names, args_cli.history_s, title)
    with mujoco.viewer.launch_passive(model, replay.data) as viewer:
        # Look down at the middle of the row of hands from in front of the fingertips. Set under the
        # viewer's lock and synced at once, else the viewer's own default camera wins.
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [0.1, HAND_SPACING_M * (len(hand_names) - 1) / 2, 0.0]
            viewer.cam.distance = 0.3 + 0.22 * len(hand_names)
            viewer.cam.azimuth = 180.0
            viewer.cam.elevation = -50.0
        viewer.sync()
        while run_once(replay, viewer, live_plot) and args_cli.loop:
            pass
        # Inside the viewer's block, so the viewer stays open (on the last pose) too.
        if live_plot.is_open():
            print("replay finished; close the plot window to exit")
            live_plot.keep_open()


if __name__ == "__main__":
    main()
