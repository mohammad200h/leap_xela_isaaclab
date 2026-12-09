"""Load the real-hand system-identification recordings as ``mujoco.sysid`` trajectories.

The recorder (LeapXELA_Hardware_ws ... mechanical_pen_data_collection/sysid_run.py) exports each
trial to ``<export_dir>/<trial>.pt`` and lists them in ``<export_dir>/index.json``. A trial is one
finger following an excitation trajectory (slow drifts plus chirps) while the other fingers rest.
Every ``.pt`` holds, on a uniform 60 Hz grid, in sim angles (radians) and Isaac Lab's joint order:

- ``time``         (num_samples,)      seconds from the first command;
- ``des_dof_pos``  (num_samples, 16)   the position command in force at each sample (what the
  servos were told to reach; held constant between commands);
- ``dof_pos``      (num_samples, 16)   the measured joint angles;
- ``joint_names``  the 16 joint names, which must equal ``hand_model.JOINT_NAMES``.
"""

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path

import mujoco
import numpy as np
import torch
from mujoco import sysid

from leap_xela_isaaclab.sysid.hand_model import JOINT_NAMES, actuator_name, sensor_name

DEFAULT_EXPORT_DIR = Path(
    "/home/mamad/PhD/LeapXELA_Hardware_ws/ros_ws/demonstrations/sysid/export_20261204_152739"
)

VALIDATION_SPEED_SCALES: tuple[float, ...] = (0.75,)
"""Trials recorded at these speed scales are held out of the fit and used to check it. They are the
fastest ones, so they test whether the fitted model also holds for motions faster than it saw."""


@dataclasses.dataclass(frozen=True)
class Trial:
    """One recorded trial, as listed in ``index.json`` and loaded from its ``.pt`` file."""

    name: str
    """The ``.pt`` file name without its extension."""
    finger: str
    """The excited finger: "if", "mf", "rf" or "th"."""
    speed_scale: float
    """The recorder's speed setting; higher means faster chirps."""
    times: np.ndarray
    """(num_samples,) seconds from the first command, uniform 60 Hz."""
    commanded_joint_pos: np.ndarray
    """(num_samples, 16) position commands in Isaac Lab joint order, radians."""
    measured_joint_pos: np.ndarray
    """(num_samples, 16) measured joint angles in Isaac Lab joint order, radians."""
    measured_joint_vel: np.ndarray
    """(num_samples, 16) measured joint velocities in Isaac Lab joint order, rad/s."""
    moved_joints: tuple[str, ...]
    """The joints this trial excited; the others were held at the rest pose."""


def load_trials(export_dir: Path = DEFAULT_EXPORT_DIR) -> list[Trial]:
    """Read every trial listed in ``<export_dir>/index.json``.

    Raises:
        ValueError: if a trial was recorded with the palm in another orientation than horizontal
            (the sysid model has the palm level), or if its joints are not in Isaac Lab's order.
    """
    index = json.loads((export_dir / "index.json").read_text())

    trials = []
    for entry in index["trials"]:
        if entry["palm_orientation"] != "horizontal":
            raise ValueError(
                f"Trial {entry['file']} was recorded with palm_orientation="
                f"{entry['palm_orientation']!r}; the sysid model only has a level, upward palm "
                "('horizontal')."
            )

        # weights_only=False: the files also hold plain Python metadata (lists, dicts), not just tensors.
        arrays = torch.load(export_dir / entry["file"], weights_only=False)
        if tuple(arrays["joint_names"]) != JOINT_NAMES:
            raise ValueError(
                f"Trial {entry['file']} has joints {arrays['joint_names']}, expected Isaac Lab's "
                f"order {list(JOINT_NAMES)}."
            )

        trials.append(Trial(
            name=Path(entry["file"]).stem,
            finger=entry["finger"],
            speed_scale=float(entry["speed_scale"]),
            times=arrays["time"].double().numpy(),
            commanded_joint_pos=arrays["des_dof_pos"].double().numpy(),
            measured_joint_pos=arrays["dof_pos"].double().numpy(),
            measured_joint_vel=arrays["dof_vel"].double().numpy(),
            moved_joints=tuple(entry["moved_joints"]),
        ))
    return trials


def start_once_tracking(trial: Trial, max_error_rad: float = 0.15, hold_s: float = 1.0) -> Trial:
    """The trial from the first moment its moved joints follow their commands, with time re-zeroed.

    Why: the real rf_mcp sticks at its rest pose (0.13 rad hyperextended) and only breaks free 3-6 s
    into every rf trial, while its command is already up to 1.5 rad away. No joint damping or
    friction value reproduces that, and fitting it would distort the mcp values all three fingers
    share. So the replay starts once every moved joint has stayed within ``max_error_rad`` of its
    command for ``hold_s``, from the measured position and velocity there. For the other fingers
    that is the first sample.

    Raises:
        ValueError: if the moved joints never track for ``hold_s``.
    """
    moved_columns = [JOINT_NAMES.index(joint) for joint in trial.moved_joints]
    tracking_error = np.abs(trial.measured_joint_pos - trial.commanded_joint_pos)[:, moved_columns]
    tracking = np.all(tracking_error <= max_error_rad, axis=1)

    # First sample that starts a run of hold_samples tracking samples.
    hold_samples = int(round(hold_s / np.median(np.diff(trial.times))))
    run_lengths = np.convolve(tracking.astype(int), np.ones(hold_samples, dtype=int), mode="valid")
    starts = np.flatnonzero(run_lengths == hold_samples)
    if len(starts) == 0:
        raise ValueError(
            f"Trial {trial.name}: joints {trial.moved_joints} never stay within {max_error_rad} rad of "
            f"their commands for {hold_s} s."
        )
    first = int(starts[0])

    return dataclasses.replace(
        trial,
        times=trial.times[first:] - trial.times[first],
        commanded_joint_pos=trial.commanded_joint_pos[first:],
        measured_joint_pos=trial.measured_joint_pos[first:],
        measured_joint_vel=trial.measured_joint_vel[first:],
    )


def split_train_validation(trials: Sequence[Trial]) -> tuple[list[Trial], list[Trial]]:
    """Split the trials into the ones the fit uses and the held-out ones it is checked on
    (those at ``VALIDATION_SPEED_SCALES``)."""
    train = [trial for trial in trials if trial.speed_scale not in VALIDATION_SPEED_SCALES]
    validation = [trial for trial in trials if trial.speed_scale in VALIDATION_SPEED_SCALES]
    return train, validation


def to_model_order(joint_values: np.ndarray, names_in_model: Sequence[str]) -> np.ndarray:
    """Reorder columns from Isaac Lab's joint order to the compiled model's order.

    Args:
        joint_values: (num_samples, 16) values in ``JOINT_NAMES`` order.
        names_in_model: the 16 MuJoCo element names (actuators or sensors) in model order, each
            built from a joint name.
    """
    column_of_joint = {joint: column for column, joint in enumerate(JOINT_NAMES)}
    joint_of_element = {sensor_name(joint): joint for joint in JOINT_NAMES}
    joint_of_element |= {actuator_name(joint): joint for joint in JOINT_NAMES}
    columns = [column_of_joint[joint_of_element[name]] for name in names_in_model]
    return joint_values[:, columns]


def trial_to_sysid_inputs(
    model: mujoco.MjModel, trial: Trial
) -> tuple[np.ndarray, sysid.TimeSeries, sysid.TimeSeries]:
    """The three things ``sysid.ModelSequences`` needs for one trial.

    1. Initial state: the first measured pose and velocity.
    2. Commands, resampled to the physics step by holding each 60 Hz command until the next one,
       as the servos did. (The sysid rollout would otherwise interpolate linearly between commands,
       which runs ahead of the real servo by half a sample.)
    3. Measured joint angles, columns in the model's sensor order.

    Returns:
        ``(initial_state, commands, measured_joint_pos)``.
    """
    # 1. Initial state.
    initial_state = sysid.create_initial_state(
        model,
        qpos=trial.measured_joint_pos[0],
        qvel=trial.measured_joint_vel[0],
        # mujoco.sysid names a joint's position "<joint>_qpos" and its velocity "<joint>_qvel".
        qpos_names=[f"{joint}_qpos" for joint in JOINT_NAMES],
        qvel_names=[f"{joint}_qvel" for joint in JOINT_NAMES],
    )

    # 2. Commands, held between samples, on the physics-step grid.
    actuator_names = [model.actuator(index).name for index in range(model.nu)]
    commands_60hz = sysid.TimeSeries.from_control_names(
        trial.times,
        to_model_order(trial.commanded_joint_pos, actuator_names),
        model,
    )
    commands = commands_60hz.resample(target_dt=model.opt.timestep, method="zero_order_hold")

    # 3. Measured joint angles.
    sensor_names = [model.sensor(index).name for index in range(model.nsensor)]
    measured_joint_pos = sysid.TimeSeries.from_names(
        trial.times,
        to_model_order(trial.measured_joint_pos, sensor_names),
        model,
    )
    return initial_state, commands, measured_joint_pos


def build_model_sequences(name: str, spec: mujoco.MjSpec, trials: Sequence[Trial]) -> sysid.ModelSequences:
    """Pair the hand's spec with these trials, in the form ``mujoco.sysid`` fits against."""
    model = spec.compile()
    initial_states, commands, measurements = [], [], []
    for trial in trials:
        initial_state, trial_commands, measured_joint_pos = trial_to_sysid_inputs(model, trial)
        initial_states.append(initial_state)
        commands.append(trial_commands)
        measurements.append(measured_joint_pos)

    return sysid.ModelSequences(
        name=name,
        spec=spec,
        sequence_name=[trial.name for trial in trials],
        initial_state=initial_states,
        control=commands,
        sensordata=measurements,
    )


def pick_trial(finger: str, split: str, trial_number: int, export_dir: Path = DEFAULT_EXPORT_DIR) -> Trial:
    """The ``trial_number``-th trial (0 = first) of ``finger`` in ``split`` ("train" or "validation"),
    started once its joints track (``start_once_tracking``).

    Raises:
        ValueError: if the finger has fewer trials than that in the split.
    """
    trials = [start_once_tracking(trial) for trial in load_trials(export_dir)]
    trials = dict(zip(("train", "validation"), split_train_validation(trials), strict=True))[split]
    finger_trials = [trial for trial in trials if trial.finger == finger]
    if trial_number >= len(finger_trials):
        raise ValueError(f"Trial number {trial_number}: finger {finger!r} has only {len(finger_trials)} trials in the {split} split.")
    return finger_trials[trial_number]
