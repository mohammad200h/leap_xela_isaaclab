"""LEAP-XELA reorientation with XELA fingertip touch in the policy observation (Lesson 12).

Everything is :class:`LeapXelaReorientEnvCfg` (Lesson 10). This file adds two things:

    scene.tactile                    -> the XELA fingertip sensor (4 fingertips x 24 taxels)
    observations.policy.fingertip_touch -> its normal forces, squashed to [0, 1), 96 numbers

The sensor reads Newton's contacts, so this task runs on ``physics=newton_mjwarp`` (the default) only.
"""

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from leap_xela_isaaclab.sensors.xela_tactile import XelaTactileCfg

from .agents.rsl_rl_ppo_cfg import LeapXelaReorientPPORunnerCfg
from .env_cfg import LeapXelaReorientEnvCfg, LeapXelaReorientSceneCfg

TOUCH_FORCE_SCALE = 1.0
"""Force [N] at which a taxel's observation reaches tanh(1) = 0.76. A first guess: a cube of about 0.1 kg
held by three or four fingertips puts roughly 0.3-1 N on each. Check it against Lesson 12's histogram."""


def fingertip_touch(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg = SceneEntityCfg("tactile"), force_scale: float = 1.0
) -> torch.Tensor:
    """Taxel normal forces of every fingertip, ``tanh(force / force_scale)``, flattened to (num_envs, F * T)."""
    forces = env.scene.sensors[sensor_cfg.name].data.taxel_normal_forces.torch
    return torch.tanh(forces / force_scale).flatten(start_dim=1)


@configclass
class LeapXelaTouchSceneCfg(LeapXelaReorientSceneCfg):
    """Lesson 10's scene plus the XELA fingertip sensor."""

    tactile: XelaTactileCfg = XelaTactileCfg(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class LeapXelaTouchReorientEnvCfg(LeapXelaReorientEnvCfg):
    """:class:`LeapXelaReorientEnvCfg` with fingertip touch in the policy observation."""

    scene: LeapXelaTouchSceneCfg = LeapXelaTouchSceneCfg()

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.fingertip_touch = ObsTerm(
            func=fingertip_touch,
            params={"sensor_cfg": SceneEntityCfg("tactile"), "force_scale": TOUCH_FORCE_SCALE},
        )


@configclass
class LeapXelaTouchPPORunnerCfg(LeapXelaReorientPPORunnerCfg):
    """Lesson 10's PPO settings, logged under their own experiment name."""

    experiment_name = "leap_xela_reorient_touch"
