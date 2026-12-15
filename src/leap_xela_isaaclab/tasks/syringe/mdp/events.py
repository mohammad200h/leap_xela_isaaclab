"""Reset terms of the syringe task. """

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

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
    






