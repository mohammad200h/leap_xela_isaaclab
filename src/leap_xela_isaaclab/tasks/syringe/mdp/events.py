"""Reset terms of the syringe task. """

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class randomize_joint_dry_friction(ManagerTermBase):
    """Scale each selected joint's dry friction by a random factor, leaving its viscous damping alone.

    What happens at every call:
      1. For each resetting env and each selected joint, draw a factor uniformly from ``scale_range``.
      2. Write the joint's original dry friction times that factor into the simulator.

    Isaac Lab's ``randomize_joint_parameters`` does this too, but it also scales the joints' viscous friction
    by its own draw from the same range. On this hand that viscous friction is the 0.2 N·m·s/rad of passive
    damping Newton reads from the USD, so with a range of (0.5, 2.0) the total damping would swing from about
    0.24 to 0.66. The real hand's damping was measured lower than the simulated 0.4, not higher.

    The class form keeps the original friction, read once when the env is built, so that each draw scales the
    original and not the previous draw.

    Params:
        asset_cfg: the articulation and the joints to change.
        scale_range: lowest and highest factor.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self.asset = env.scene[asset_cfg.name]
        self.original_friction = self.asset.data.joint_friction_coeff.torch.clone()

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | slice,
        asset_cfg: SceneEntityCfg,
        scale_range: tuple[float, float],
    ) -> None:
        # The env's first reset passes slice(None) for "all envs"; turn it into indices to index rows with.
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        joint_ids = asset_cfg.joint_ids
        if isinstance(joint_ids, slice):
            joint_ids = torch.arange(self.asset.num_joints, device=env.device)[joint_ids]
        else:
            joint_ids = torch.as_tensor(joint_ids, device=env.device)

        # 1. One factor per (resetting env, joint).
        scales = math_utils.sample_uniform(*scale_range, (len(env_ids), len(joint_ids)), env.device)

        # 2. Only the dry friction: no joint_viscous_friction_coeff argument, so the damping stays as it is.
        original_friction = self.original_friction[env_ids[:, None], joint_ids]
        self.asset.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=original_friction * scales, joint_ids=joint_ids, env_ids=env_ids
        )

def reset_syringe_above_palm(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice,
    gripped_point: tuple[float, float, float],
    distance_from_needle: float,
    position_noise: float,
    max_heading: float,
    max_roll: float,
    extension_range: tuple[float, float],
) -> None:
    """Place the syringe at rest just above the palm, lying across it, with the plunger pulled out.

    What happens, in order:
      1. Orientation: the default one (barrel across the palm, plunger on the thumb's side), rolled by a random
         angle about the barrel's own axis and then turned by a random angle about the vertical axis.
      2. Position: the part of the barrel that the fingers will grip goes to ``gripped_point`` plus noise.
      3. Plunger: pulled out by a random extension.
      4. All velocities: zero. Gravity then drops the syringe onto the palm.

    Args:
        env_ids: (num_resetting_envs,) indices of the envs being reset, or a slice (the first full reset).
        gripped_point: where the gripped part of the barrel starts, in the env's frame [m].
        distance_from_needle: how far from the needle tip that part is [m].
        position_noise: largest random shift along each of x, y and z [m].
        max_heading: largest random turn about the vertical axis, either way [rad].
        max_roll: largest random roll about the barrel's axis, either way [rad].
        extension_range: smallest and largest plunger extension [m].
    """
    syringe = env.scene["syringe"]
    device = env.device

    # The env's first reset passes slice(None) for "all envs"; turn it into indices so its length is known.
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=device)[env_ids]
    num_resets = len(env_ids)

    # 1. Orientation. Quaternions apply right to left: 
    #    first the roll (in the housing's own frame, where the
    #    barrel is the z axis), then the default orientation, 
    #    then the heading (about the world's z axis).
    no_turn = torch.zeros(num_resets, device=device)
    roll_angles = math_utils.sample_uniform(-max_roll, max_roll, (num_resets,), device)
    heading_angles = math_utils.sample_uniform(-max_heading, max_heading, (num_resets,), device)

    roll = math_utils.quat_from_euler_xyz(no_turn, no_turn, roll_angles)
    heading = math_utils.quat_from_euler_xyz(no_turn, no_turn, heading_angles)

    default_orientation = syringe.data.default_root_pose.torch[env_ids, 3:7]
    orientations = math_utils.quat_mul(heading, math_utils.quat_mul(
        default_orientation, roll
    ))

     # 2. Position. The simulator wants the housing's origin,
     #    which is the needle tip, so walk back along the barrel.
    noise = math_utils.sample_uniform(-position_noise, position_noise, (num_resets, 3), device)
    gripped_points = torch.tensor(gripped_point, device=device) + env.scene.env_origins[env_ids] + noise
    needle_to_gripped_point = torch.tensor([0.0, 0.0, distance_from_needle], device=device).expand(num_resets, 3)
    needle_tips = gripped_points - math_utils.quat_apply(orientations, needle_to_gripped_point)

    # 3. Plunger. The joint is negative when 
    #    the plunger is out (see assets/syringe.py).
    extensions = math_utils.sample_uniform(*extension_range, (num_resets, 1), device)

    # Write the pose and plunger position computed above into the simulator.
    syringe.write_root_pose_to_sim_index(
        root_pose=torch.cat([needle_tips, orientations], dim=1),
        env_ids=env_ids
    )
    syringe.write_joint_position_to_sim_index(position=-extensions, env_ids=env_ids)

    # 4. Velocities: without this, a dropped syringe 
    #    would keep its falling speed into the next episode.
    syringe.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros(num_resets, 6, device=device),
        env_ids=env_ids
    )
    syringe.write_joint_velocity_to_sim_index(
        velocity=torch.zeros(num_resets, 1, device=device), 
        env_ids=env_ids
    )


GRIPPED_START_KEYS = (
    "hand_joint_pos",
    "hand_joint_vel",
    "hand_joint_target",
    "syringe_root_pose",
    "syringe_root_vel",
    "plunger_pos",
    "plunger_vel",
)
"""What one gripped start holds, one row per start. Written by scripts/syringe/make_gripped_starts.py.

hand_joint_pos, hand_joint_vel, hand_joint_target: (num_starts, 16) [rad, rad/s], in the hand's joint order.
syringe_root_pose: (num_starts, 7) needle-tip position in the env's frame [m] and quaternion (x, y, z, w).
syringe_root_vel: (num_starts, 6) linear [m/s] and angular [rad/s] velocity.
plunger_pos, plunger_vel: (num_starts, 1) the plunger joint [m, m/s].
"""


class reset_some_to_gripped_start(ManagerTermBase):
    """Start a random share of the resetting envs with the housing already gripped (a start-state curriculum).

    What happens at every reset, after the ordinary reset terms have placed the hand and the syringe:
      1. Each resetting env is picked with probability ``share``.
      2. Each picked env gets a random state from the bank: the hand's joints and PD targets, and the
         syringe's pose, velocity and plunger. The bank was recorded from a scripted grasp, so in every state
         the three grip fingers already hold the housing and the plunger is still out.

    The point is that the policy meets "now push" states from the first iteration, without first having to
    discover the grasp by chance. The other envs keep the ordinary start, so the grasp is still learned.

    The class form loads the bank once, when the env is built, instead of at every reset.

    Params:
        bank_path: the .pt file written by scripts/syringe/make_gripped_starts.py.
        share: probability that a resetting env starts gripped, 0 to 1.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        bank_path = Path(cfg.params["bank_path"])
        if not bank_path.exists():
            raise FileNotFoundError(
                f"gripped-start bank {bank_path} does not exist: build it with scripts/syringe/make_gripped_starts.py"
            )
        bank = torch.load(bank_path, map_location=env.device)
        missing_keys = [key for key in GRIPPED_START_KEYS if key not in bank]
        if missing_keys:
            raise ValueError(f"gripped-start bank {bank_path} lacks {missing_keys}; it has {sorted(bank)}")
        self.bank = {key: bank[key] for key in GRIPPED_START_KEYS}
        self.num_starts = len(self.bank["plunger_pos"])

    def __call__(
        self, env: ManagerBasedRLEnv, env_ids: Sequence[int] | slice, bank_path: str, share: float
    ) -> None:
        # The env's first reset passes slice(None) for "all envs"; turn it into indices so they can be filtered.
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]

        # 1. Which envs start gripped.
        picked = torch.rand(len(env_ids), device=env.device) < share
        picked_envs = env_ids[picked]
        if len(picked_envs) == 0:
            return

        # 2. A random start from the bank for each picked env.
        start_ids = torch.randint(self.num_starts, (len(picked_envs),), device=env.device)
        start = {key: values[start_ids] for key, values in self.bank.items()}
        write_hand(env, picked_envs, start)
        write_syringe(env, picked_envs, start)


def write_hand(env: ManagerBasedRLEnv, env_ids: torch.Tensor, start: dict[str, torch.Tensor]) -> None:
    """Put the hand of ``env_ids`` into the bank states ``start`` (see GRIPPED_START_KEYS)."""
    hand = env.scene["robot"]
    # The PD targets must be set too: the fingers squeeze the housing because their targets lie inside it.
    # With target = position the grip would go slack on the first physics step.
    # The action term then starts its smoothing (EMA) from the joint positions written here.
    hand.set_joint_position_target_index(target=start["hand_joint_target"], env_ids=env_ids)
    hand.write_joint_position_to_sim_index(position=start["hand_joint_pos"], env_ids=env_ids)
    hand.write_joint_velocity_to_sim_index(velocity=start["hand_joint_vel"], env_ids=env_ids)


def write_syringe(env: ManagerBasedRLEnv, env_ids: torch.Tensor, start: dict[str, torch.Tensor]) -> None:
    """Put the syringe of ``env_ids`` into the bank states ``start`` (see GRIPPED_START_KEYS)."""
    syringe = env.scene["syringe"]
    # The bank stores positions in the env's frame; the simulator wants world positions.
    root_pose = start["syringe_root_pose"].clone()
    root_pose[:, :3] += env.scene.env_origins[env_ids]
    syringe.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
    syringe.write_root_velocity_to_sim_index(root_velocity=start["syringe_root_vel"], env_ids=env_ids)
    syringe.write_joint_position_to_sim_index(position=start["plunger_pos"], env_ids=env_ids)
    syringe.write_joint_velocity_to_sim_index(velocity=start["plunger_vel"], env_ids=env_ids)
