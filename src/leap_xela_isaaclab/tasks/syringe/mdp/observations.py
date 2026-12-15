"""Observation terms of the syringe task. 
   Each returns one row per environment."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from leap_xela_isaaclab.assets.leap_xela import FINGERTIP_SITES

from . import state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def syringe_pose(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Needle-tip position in the env's frame [m] and barrel direction 
        (unit vector), shape (num_envs, 6).
    
        The barrel is round, so its roll about its own axis
        does not matter to the hand and is left out.
    """
    needle_tip = state.point_on_barrel(env, 0.0) - env.scene.env_origins
    return torch.cat([needle_tip, state.barrel_direction(env)], dim=1)


def plunger_extension(env: ManagerBasedRLEnv) -> torch.Tensor:
    """How far the plunger sticks out of the barrel [m], shape (num_envs, 1)."""
    return state.extension(env).unsqueeze(1)

def plunger_velocity(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Speed of the plunger [m/s], negative while it is being pushed in, 
    shape (num_envs, 1)."""
    return -env.scene["syringe"].data.joint_vel.torch[:, :1]


def thumb_to_pad(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Vector from the thumb tip to the centre of the plunger's pad [m], 
    shape (num_envs, 3)."""
    return state.pad_position(env) - state.tip_positions(env, ("th_tip",))[:, 0]

def fingertip_positions(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Positions of the four fingertip pads in the env's frame [m], 
    shape (num_envs, 12)."""
    positions = state.tip_positions(env, tuple(FINGERTIP_SITES))
    return (positions - env.scene.env_origins.unsqueeze(1)).flatten(start_dim=1)

def fingers_pressing(env: ManagerBasedRLEnv, max_force: float = 5.0) -> torch.Tensor:
    """How hard each grip finger presses the housing into the palm [N], 
    capped, shape (num_envs, 3)."""
    # Contact forces can spike for one step; without the cap a spike would upset 
    # the observation normalizer.
    return state.pressing_forces(env).clamp(max=max_force)
