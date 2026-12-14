"""Replay real-hand recordings in Isaac Lab (Newton / MJWarp, as in training).

Used by scripts/sysid/replay_isaac.py (error tables) and scripts/sysid/plot_replay.py (plots).

One hand is spawned per (trial, parameter set). Each hand:

1. stands palm level and facing up, like the real hand during the recordings;
2. gets its parameter set's joint damping, armature, friction and link masses;
3. starts at its trial's first measured pose and velocity;
4. follows the trial's commands: each 60 Hz command is held for 2 physics steps of 1/120 s and shifted
   later by the parameter set's delay.

The joint angles are read at the recording's sample times.

Importing this module imports Isaac Lab, so a script must call ``launch_simulation`` before using the
scene (see the scripts).
"""

import json
from collections.abc import Sequence
from pathlib import Path

import mujoco
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass, instantiate, replace

from leap_xela_isaaclab.assets.leap_xela import LEAP_XELA_CFG
from leap_xela_isaaclab.sysid.fitting import scored_joint_weights
from leap_xela_isaaclab.sysid.hand_model import FINGERS, HAND_MJCF, JOINT_NAMES, PALM_BODY, TRAINING_PHYSICS_DT, level_palm_quat
from leap_xela_isaaclab.sysid.parameters import NOMINAL_DELAY_S
from leap_xela_isaaclab.sysid.recordings import Trial
from leap_xela_isaaclab.tasks.reorient.config.leap_xela.leap_xela_common import PhysicsCfg

PHYSICS_STEPS_PER_SAMPLE = 2
"""The recordings are at 60 Hz and the physics at 120 Hz: each recorded command lasts 2 steps."""


def root_rotation_for_level_palm() -> tuple[float, float, float, float]:
    """The hand's root rotation (x, y, z, w, Isaac Lab's order) that makes the palm level.

    The USD keeps the MJCF's palm orientation under the root, pitched 17.7 degrees. Rotating the root
    by (level palm) x (MJCF palm)^-1 puts the palm where the MuJoCo sysid model has it.
    """
    mjcf_palm_quat = np.array(mujoco.MjSpec.from_file(str(HAND_MJCF)).body(PALM_BODY).quat, dtype=np.float64)
    inverse_palm_quat = np.zeros(4)
    mujoco.mju_negQuat(inverse_palm_quat, mjcf_palm_quat)
    root_quat = np.zeros(4)
    mujoco.mju_mulQuat(root_quat, level_palm_quat(mjcf_palm_quat), inverse_palm_quat)

    # MuJoCo is (w, x, y, z); Isaac Lab 3 is (x, y, z, w).
    w, x, y, z = root_quat
    return (float(x), float(y), float(z), float(w))


@configclass
class SysidSceneCfg(InteractiveSceneCfg):
    """Just the hand, palm level and facing up. No ground: nothing should touch it."""

    robot: ArticulationCfg = replace(
        LEAP_XELA_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=replace(LEAP_XELA_CFG.init_state, rot=root_rotation_for_level_palm()),
    )


def load_parameter_sets(result_path: Path) -> dict[str, dict]:
    """The two parameter sets to compare, "mjcf" (today's values) and "fitted" (from fit.py).

    Each is ``{"per_joint": {joint: {"damping", "armature", "friction", "stiffness"}},
    "mass_multiplier": {finger: x}, "delay_s": s}``.
    """
    result = json.loads(result_path.read_text())

    # The MJCF values, as the training cfg has them (joint_and_actuator.json, read from the MJCF).
    mjcf_actuator = LEAP_XELA_CFG.actuators["fingers"]
    mjcf_per_joint = {
        joint: {"damping": mjcf_actuator.damping, "armature": mjcf_actuator.armature,
                "friction": mjcf_actuator.friction, "stiffness": mjcf_actuator.stiffness}
        for joint in JOINT_NAMES
    }
    return {
        "mjcf": {"per_joint": mjcf_per_joint, "mass_multiplier": dict.fromkeys(FINGERS, 1.0), "delay_s": NOMINAL_DELAY_S},
        "fitted": {
            "per_joint": result["isaac_lab_actuator_per_joint"],
            "mass_multiplier": result["link_mass_multiplier"],
            "delay_s": result["delay_s"],
        },
    }


def simulation_cfg(device: str) -> sim_utils.SimulationCfg:
    """Training's physics: Newton MJWarp, dt 1/120 s.

    PhysicsCfg is a bundle of presets (PhysX / Newton); training's default entry is Newton MJWarp.
    """
    return sim_utils.SimulationCfg(dt=TRAINING_PHYSICS_DT, device=device, physics=PhysicsCfg().newton_mjwarp)


def build_sim_and_scene(sim_cfg: sim_utils.SimulationCfg, num_envs: int) -> tuple:
    """Create the simulation and ``num_envs`` hands; returns ``(sim, scene)``.

    Call it inside ``launch_simulation(sim_cfg, launcher_args)``, which starts the physics runtime.
    """
    sim = SimulationContext(sim_cfg)
    scene = instantiate(SysidSceneCfg(num_envs=num_envs, env_spacing=0.5))
    sim.reset()
    return sim, scene


def palm_normal_tilt_degrees(robot) -> float:
    """Angle between the first hand's palm normal (the palm body's local -y axis) and world +z."""
    palm_index = robot.body_names.index(PALM_BODY)
    x, y, z, w = robot.data.body_quat_w.torch[0, palm_index].cpu().numpy()
    palm_rotation = np.zeros(9)
    mujoco.mju_quat2Mat(palm_rotation, np.array([w, x, y, z], dtype=np.float64))
    palm_normal_z = -palm_rotation.reshape(3, 3)[2, 1]
    return float(np.degrees(np.arccos(np.clip(palm_normal_z, -1.0, 1.0))))


def write_parameters(robot, env_ids: torch.Tensor, parameter_set: dict, device: str) -> None:
    """Write one parameter set into the hands ``env_ids``: joint damping, armature, friction, and
    each finger's link masses and inertias scaled by its multiplier."""
    num_envs = len(env_ids)

    # Joint values, one row per env, columns in the articulation's joint order.
    def per_joint(field: str) -> torch.Tensor:
        values = torch.tensor([parameter_set["per_joint"][joint][field] for joint in robot.joint_names], device=device)
        return values.repeat(num_envs, 1)

    robot.write_joint_damping_to_sim_index(damping=per_joint("damping"), env_ids=env_ids)
    robot.write_joint_armature_to_sim_index(armature=per_joint("armature"), env_ids=env_ids)
    # Newton keeps a second, passive joint damping (Isaac Lab calls it "viscous friction") next to the
    # actuator's damping, and the USD importer fills it with the MJCF's 0.2. MuJoCo's model has only
    # one damping term (see leap_xela.py), so zero the passive one: otherwise each hand here would
    # have damping + 0.2.
    robot.write_joint_friction_coefficient_to_sim_index(
        joint_friction_coeff=per_joint("friction"),
        joint_viscous_friction_coeff=torch.zeros(num_envs, robot.num_joints, device=device),
        env_ids=env_ids,
    )

    # Link masses and inertias, scaled from the USD's values per finger (bodies are named <finger>_...).
    body_multiplier = torch.ones(robot.num_bodies, device=device)
    for body_index, body in enumerate(robot.body_names):
        finger = body.split("_")[0]
        if finger in parameter_set["mass_multiplier"]:
            body_multiplier[body_index] = parameter_set["mass_multiplier"][finger]
    masses = robot.data.body_mass.torch[env_ids].clone() * body_multiplier
    inertias = robot.data.body_inertia.torch[env_ids].clone() * body_multiplier[:, None]
    robot.set_masses_index(masses=masses, env_ids=env_ids)
    robot.set_inertias_index(inertias=inertias, env_ids=env_ids)


def commands_per_physics_step(trials: Sequence[Trial], delays_steps: Sequence[int], num_physics_steps: int) -> np.ndarray:
    """(num_physics_steps, num_envs, 16) every hand's joint target at every physics step, in JOINT_NAMES order.

    Each 60 Hz command is held for PHYSICS_STEPS_PER_SAMPLE steps and shifted later by the hand's
    delay (the first command is held during the delay). After its trial ends a hand keeps the last
    command; those steps are never compared with anything.
    """
    targets = []
    for trial, delay_steps in zip(trials, delays_steps, strict=True):
        steps = np.arange(num_physics_steps)
        sample_index = np.clip((steps - delay_steps) // PHYSICS_STEPS_PER_SAMPLE, 0, len(trial.times) - 1)
        targets.append(trial.commanded_joint_pos[sample_index])
    return np.stack(targets, axis=1)


class ReplaySession:
    """Replays ``trials[i]`` on hand i with ``parameter_sets[i]``, one recorded sample at a time.

    Built for both batch use (``replay`` runs it to the end) and live viewing (call ``step_sample``
    in your own loop and draw between calls).

    A *playback* hand (``playback_hands``) is not simulated: before each sample it is put exactly at
    its trial's recorded pose and velocity, so a viewer shows the real hand's motion next to the
    simulated ones. Physics still runs on it between samples, so it drifts for 1/60 s each time;
    only its pose at the sample instants is the recording.
    """

    def __init__(self, sim, scene, trials: Sequence[Trial], parameter_sets: Sequence[dict], playback_hands: Sequence[int] = ()):
        """
        Args:
            sim, scene: from ``build_sim_and_scene``, with exactly ``len(trials)`` hands.
            trials: one trial per hand.
            parameter_sets: one parameter set (see ``load_parameter_sets``) per hand; a playback
                hand's set only affects how it drifts between samples.
            playback_hands: indices of the hands that show the recording instead of being simulated.
        """
        if len(trials) != scene.num_envs or len(parameter_sets) != scene.num_envs:
            raise ValueError(
                f"ReplaySession needs one trial and one parameter set per hand: got {len(trials)} trials, "
                f"{len(parameter_sets)} parameter sets for {scene.num_envs} hands."
            )
        self.sim, self.scene, self.trials = sim, scene, list(trials)
        self.robot = scene["robot"]
        self.device = sim.device
        self.num_samples = max(len(trial.times) for trial in trials)
        """Samples in the longest trial; shorter trials hold their last command (and pose) after their end."""
        self._playback_hands = torch.tensor(list(playback_hands), dtype=torch.long, device=self.device)

        # Column maps between the articulation's joint order and JOINT_NAMES order.
        self._isaac_columns = [JOINT_NAMES.index(joint) for joint in self.robot.joint_names]
        self._our_columns = [self.robot.joint_names.index(joint) for joint in JOINT_NAMES]

        # Parameters, written once per group of hands that shares a parameter set.
        for parameter_set in {id(p): p for p in parameter_sets}.values():
            hands = torch.tensor([i for i, p in enumerate(parameter_sets) if p is parameter_set], device=self.device)
            write_parameters(self.robot, hands, parameter_set, self.device)

        # Joint targets for every physics step, shifted by each hand's delay.
        num_physics_steps = self.num_samples * PHYSICS_STEPS_PER_SAMPLE
        delays_steps = [int(round(p["delay_s"] / TRAINING_PHYSICS_DT)) for p in parameter_sets]
        targets = commands_per_physics_step(trials, delays_steps, num_physics_steps)[:, :, self._isaac_columns]
        self._targets = torch.tensor(targets, dtype=torch.float32, device=self.device)

        # Recorded pose and velocity of every hand at every sample (each trial padded with its last
        # sample), for the playback hands.
        self._recorded_pos = self._padded_per_sample([trial.measured_joint_pos for trial in trials])
        self._recorded_vel = self._padded_per_sample([trial.measured_joint_vel for trial in trials])

        self.restart()

    def _padded_per_sample(self, per_trial: list[np.ndarray]) -> torch.Tensor:
        """(num_samples, num_hands, 16) in the articulation's joint order, each trial padded with its last row."""
        rows = [np.clip(np.arange(self.num_samples), 0, len(values) - 1) for values in per_trial]
        stacked = np.stack([values[row_index] for values, row_index in zip(per_trial, rows, strict=True)], axis=1)
        return torch.tensor(stacked[:, :, self._isaac_columns], dtype=torch.float32, device=self.device)

    def restart(self) -> None:
        """Put every hand at its trial's first measured pose and velocity, ready for sample 0."""
        self.robot.write_joint_position_to_sim_index(position=self._recorded_pos[0])
        self.robot.write_joint_velocity_to_sim_index(velocity=self._recorded_vel[0])
        self.scene.reset()
        self.next_sample = 0

    def step_sample(self) -> np.ndarray:
        """Read every hand's joint angles at the current sample, then advance the physics to the next one.

        Returns:
            (num_hands, 16) joint angles at sample ``next_sample`` (before this call), JOINT_NAMES order.
        """
        sample = self.next_sample
        if sample >= self.num_samples:
            raise ValueError(f"step_sample: the trials have {self.num_samples} samples, all already replayed.")

        # Playback hands jump to the recorded pose of this sample.
        if len(self._playback_hands):
            self.robot.write_joint_position_to_sim_index(position=self._recorded_pos[sample, self._playback_hands], env_ids=self._playback_hands)
            self.robot.write_joint_velocity_to_sim_index(velocity=self._recorded_vel[sample, self._playback_hands], env_ids=self._playback_hands)

        # Sample k is the state after 2k physics steps, i.e. at k / 60 s, as in the recording.
        joint_pos = self.robot.data.joint_pos.torch[:, self._our_columns].cpu().numpy()
        for step in range(sample * PHYSICS_STEPS_PER_SAMPLE, (sample + 1) * PHYSICS_STEPS_PER_SAMPLE):
            self.robot.actuators.target_command.set_position_index(value=self._targets[step])
            self.scene.write_data_to_sim()
            self.sim.step()
            self.scene.update(TRAINING_PHYSICS_DT)
        self.next_sample += 1
        return joint_pos


def replay(sim, scene, trials: Sequence[Trial], parameter_sets: Sequence[dict]) -> np.ndarray:
    """Replay ``trials[i]`` on hand i with ``parameter_sets[i]`` from start to end.

    Returns:
        (num_samples_max, num_hands, 16) simulated joint angles at the recording's sample times, in
        JOINT_NAMES order. Rows past a trial's end are the hand holding its last command.
    """
    session = ReplaySession(sim, scene, trials, parameter_sets)
    return np.stack([session.step_sample() for _ in range(session.num_samples)])


def rms_per_joint(simulated: np.ndarray, trials: Sequence[Trial]) -> dict[str, float]:
    """RMS error (rad) per joint over the samples and joints each trial scores.

    Args:
        simulated: (num_samples_max, num_trials, 16) from ``replay``, one column per trial.
    """
    squared_error_sum = np.zeros(len(JOINT_NAMES))
    num_scored = np.zeros(len(JOINT_NAMES))
    for trial_index, trial in enumerate(trials):
        num_samples = len(trial.times)
        error = simulated[:num_samples, trial_index] - trial.measured_joint_pos
        weights = scored_joint_weights(trial)
        squared_error_sum += np.sum(error**2, axis=0) * weights
        num_scored += num_samples * weights
    return {
        joint: float(np.sqrt(squared_error_sum[column] / num_scored[column]))
        for column, joint in enumerate(JOINT_NAMES)
        if num_scored[column] > 0
    }
