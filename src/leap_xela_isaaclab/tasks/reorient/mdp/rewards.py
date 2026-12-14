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


def reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Implement the task's reward term."""
    raise NotImplementedError("Implement the reward term.")


def orientation_closeness(
    env: ManagerBasedRLEnv, command_name: str, object_cfg: SceneEntityCfg = SceneEntityCfg("object")
) -> torch.Tensor:
    """How much of the largest possible orientation error is already closed: pi minus the error, in radians.

    Added next to the core task's 1 / (error + 0.1) term. That term is nearly flat far from the goal
    (error 3.0 -> 1.3 rad only raises it from 0.32 to 0.71 per step), so turning the cube toward a distant
    goal earns almost nothing. This term pays the same for every radian closed, near the goal or far from it.

    It is pi - error (0 to pi) rather than a penalty -error on purpose: a penalty would make the per-step
    reward negative far from the goal (about -1 at 2.2 rad, the typical error of a uniform goal), and then
    dropping the cube to end the episode early would raise the return.

    Returns:
        (num_envs,) pi minus the angle between each env's cube orientation and its goal orientation [rad].
    """
    cube = env.scene[object_cfg.name]
    goal_orientation = env.command_manager.get_term(command_name).quat_command_w
    cube_orientation = cube.data.root_quat_w.torch
    error = math_utils.quat_error_magnitude(cube_orientation, goal_orientation)
    return torch.pi - error
