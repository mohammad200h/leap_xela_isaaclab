# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def non_finite_state(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """True for envs whose hand or cube state contains NaN/inf.

    Rarely (about one env in a few hundred million steps) MJWarp blows up. Without this term the NaN reaches
    the observations and RSL-RL's ``check_nan`` stops the whole run. With it, the env's episode ends and the
    normal reset starts a fresh one before the observations are built.

    Use it with ``time_out=True``: PPO then treats the episode as cut off (bootstrapping from the value of
    the last good state) instead of as a real ending worth 0. The reward of the blow-up step itself is set
    to 0 by ``NanSafeRewardManager`` (``tasks/reorient/env.py``).
    """
    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]
    finite = (
        torch.isfinite(robot.data.joint_pos.torch).all(dim=1)
        & torch.isfinite(robot.data.joint_vel.torch).all(dim=1)
        & torch.isfinite(robot.data.body_link_pos_w.torch).flatten(1).all(dim=1)
        & torch.isfinite(obj.data.root_pose_w.torch).all(dim=1)
        & torch.isfinite(obj.data.root_vel_w.torch).all(dim=1)
    )
    bad = ~finite
    if bad.any():
        ids = bad.nonzero().flatten()
        print(f"[non_finite_state] NaN/inf physics state in {len(ids)} env(s), ending their episodes: {ids[:8].tolist()}")
    return bad
