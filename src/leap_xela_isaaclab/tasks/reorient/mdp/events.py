# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def reset(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None) -> None:
    """Implement the task's reset term."""
    raise NotImplementedError("Implement the reset term.")


def reset_cube_flat_with_random_face_and_yaw(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice,
    pose_range: dict[str, tuple[float, float]],
    max_heading_twist_deg: float = 10.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> None:
    """Reset the cube lying flat on the hand: a random face down, square to the hand up to a small twist.

    What happens, in order:
      1. Position: the cube's default position plus a uniform offset from ``pose_range`` (as the core reset).
      2. Which face is down: one of the cube's 6 faces, equally likely. Built as a quarter or half turn about
         the world x or y axis from the cube's default orientation, which lies flat on the palm.
      3. Heading: a random quarter turn (0, 90, 180 or 270 deg) about the vertical (world z) axis, plus a
         uniform twist of at most ``max_heading_twist_deg``. Applied after step 2, so the face that points
         down stays down. Steps 2 and 3 together reach all 24 ways a cube can lie flat, each slightly twisted.
      4. Velocity: zero.

    Why: the core reset gives the cube a fully random orientation. Most of those leave it on an edge or a
    corner, and with the hand frozen 24% of cubes tip off LEAP's palm within 1 s. That is 96% of a trained
    policy's drops. Lying flat is not enough on its own: measured on a frozen hand (2026-12-01), a cube
    twisted 0-10 deg from square drops in under 1% of resets, but 25-45 deg in about 15%, whichever face is
    down; a twisted cube's corners reach further out, presumably into the fingers. Hence the small twist.
    The goals stay fully random, so the policy still has to learn every rotation.

    Args:
        env_ids: (num_resetting_envs,) indices of the envs being reset, or a slice (the first full reset).
        pose_range: position offsets [m] per axis, keys "x", "y", "z", values (min, max).
        max_heading_twist_deg: largest random turn away from square to the hand [deg].
        asset_cfg: the cube.
    """
    cube = env.scene[asset_cfg.name]
    device = cube.device
    # The env's first reset passes slice(None) for "all envs"; turn it into indices so its length is known.
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=device)[env_ids]
    num_resets = len(env_ids)

    # 1. Position: default + uniform offset, in the world frame.
    default_pose = cube.data.default_root_pose.torch[env_ids]
    position_offsets = math_utils.sample_uniform_from_ranges(pose_range, ("x", "y", "z"), num_resets, device=device)
    positions = default_pose[:, 0:3] + env.scene.env_origins[env_ids] + position_offsets

    # 2. Which face points down. Each row is (axis, angle): turning the default cube about that axis puts a
    #    different face on the palm. Identity keeps the default face down; 180 deg about x puts the top down.
    x_axis = torch.tensor([1.0, 0.0, 0.0], device=device)
    y_axis = torch.tensor([0.0, 1.0, 0.0], device=device)
    face_down_turns = [
        (x_axis, 0.0),
        (x_axis, torch.pi / 2),
        (x_axis, torch.pi),
        (x_axis, -torch.pi / 2),
        (y_axis, torch.pi / 2),
        (y_axis, -torch.pi / 2),
    ]
    face_axes = torch.stack([axis for axis, _ in face_down_turns])
    face_angles = torch.tensor([angle for _, angle in face_down_turns], device=device)
    face_index = torch.randint(len(face_down_turns), (num_resets,), device=device)
    face_down_rotations = math_utils.quat_from_angle_axis(face_angles[face_index], face_axes[face_index])
    face_down_orientations = math_utils.quat_mul(face_down_rotations, default_pose[:, 3:7])

    # 3. Heading: a quarter turn plus a small twist, about the world vertical. Multiplied on the left, so it is
    #    a world-frame turn applied after step 2 and does not tip the cube off the face chosen there.
    quarter_turns = torch.randint(4, (num_resets,), device=device) * (torch.pi / 2)
    max_twist = torch.deg2rad(torch.tensor(max_heading_twist_deg, device=device))
    twists = (torch.rand(num_resets, device=device) * 2 - 1) * max_twist
    heading_angles = quarter_turns + twists
    z_axis = torch.tensor([0.0, 0.0, 1.0], device=device).expand(num_resets, 3)
    heading_rotations = math_utils.quat_from_angle_axis(heading_angles, z_axis)
    orientations = math_utils.quat_mul(heading_rotations, face_down_orientations)

    # 4. Write pose and a zero velocity into the simulation.
    cube.write_root_pose_to_sim_index(root_pose=torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros(num_resets, 6, device=device), env_ids=env_ids)
