"""
Measurements of the hand and the syringe that several task terms share.

Every function returns one row per environment. 
Positions are in the world frame unless the name says otherwise.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils

from leap_xela_isaaclab.assets.leap_xela import FINGERTIP_SITES
from leap_xela_isaaclab.assets.syringe import PAD_WHEN_PUSHED_IN

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GRIP_FINGERS = ("if", "mf", "rf")
"""The fingers that hold the barrel: index, middle, 
   ring. The thumb is free to push."""

LINKS_PER_FINGER = ("px", "md", "ds")
"""The links of a finger that can press on the barrel, 
   from the knuckle to the tip."""

MIN_PRESSING_FORCE = 0.2
"""A finger counts as gripping above this force [N]. 
   The whole syringe weighs 0.7 N."""

def extension(env: ManagerBasedRLEnv) -> torch.Tensor:
    """How far the plunger sticks out of the barrel [m], shape (num_envs,). 0 means fully pushed in."""
    # The joint is negative when the plunger is out (see assets/syringe.py).
    return -env.scene["syringe"].data.joint_pos.torch[:, 0]

def barrel_direction(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Unit vector along the barrel, from the needle to the plunger,
       shape (num_envs, 3)."""
    housing_orientation = env.scene["syringe"].data.root_link_quat_w.torch
    housing_z_axis = torch.zeros(env.num_envs, 3, device=env.device)
    housing_z_axis[:, 2] = 1.0
    return math_utils.quat_apply(housing_orientation, housing_z_axis)

def point_on_barrel(env: ManagerBasedRLEnv, distance_from_needle: float | torch.Tensor) -> torch.Tensor:
    """Point on the barrel's centre line, shape (num_envs, 3).

    Args:
        distance_from_needle: how far along the barrel [m], one number for all envs or a (num_envs, 1) tensor.
    """
    needle_tip = env.scene["syringe"].data.root_link_pos_w.torch
    return needle_tip + distance_from_needle * barrel_direction(env)

def pad_position(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Centre of the disc at the end of the plunger, where the thumb pushes, shape (num_envs, 3)."""
    return point_on_barrel(env, (PAD_WHEN_PUSHED_IN + extension(env)).unsqueeze(1))


def tip_positions(env: ManagerBasedRLEnv, tip_names: tuple[str, ...]) -> torch.Tensor:
    """Centre of each fingertip's pad, shape (num_envs, num_tips, 3).

    Args:
        tip_names: keys of ``FINGERTIP_SITES``, e.g. ``("th_tip",)``.
    """
    hand = env.scene["robot"]
    positions = []
    for tip_name in tip_names:
        # The body's own origin is at the last knuckle, 6 cm away from the pad, so add the pad's offset.
        body_name, offset_in_body = FINGERTIP_SITES[tip_name]
        body_index = hand.body_names.index(body_name)
        
        body_position = hand.data.body_link_pos_w.torch[:, body_index]
        body_orientation = hand.data.body_link_quat_w.torch[:, body_index]
        
        offset = torch.tensor(offset_in_body, device=env.device).expand(env.num_envs, 3)
        positions.append(body_position + math_utils.quat_apply(body_orientation, offset))
    return torch.stack(positions, dim=1)

def pressing_forces(env: ManagerBasedRLEnv) -> torch.Tensor:
    """How hard each grip finger presses the housing down into the palm [N], 
       shape (num_envs, 3 fingers).

    Only the downward part counts. The palm faces up, so a finger that 
    truly wraps the barrel squeezes it
    down against the palm, while a finger that merely touches 
    its side or lies under it does not.
    """
    sensor = env.scene.sensors["finger_contacts"]
    # One sensor body per finger link, one filtered partner (the housing): (num_envs, num_links, 1, 3).
    force_on_links = sensor.data.force_matrix_w.torch[:, :, 0, :]

    forces = []
    for finger_name in GRIP_FINGERS:
        link_indices = [sensor.body_names.index(f"{finger_name}_{link}") for link in LINKS_PER_FINGER]
        # The housing pushes the link up exactly as hard as the link pushes the housing down.
        forces.append(force_on_links[:, link_indices, 2].sum(dim=1))
    return torch.stack(forces, dim=1).clamp(min=0.0)

def share_of_fingers_gripping(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Share of the three grip fingers that press on the housing, 0 to 1, 
    shape (num_envs,)."""
    return (pressing_forces(env) > MIN_PRESSING_FORCE).float().mean(dim=1)

def is_successful(env: ManagerBasedRLEnv, pushed_in_below: float, min_fingers: int) -> torch.Tensor:
    """True where the plunger is in AND the hand still grips the housing, 
    shape (num_envs,).

    Args:
        pushed_in_below: the plunger counts as pushed in below this extension [m].
        min_fingers: how many of the three grip fingers must press on the housing.
    """
    pushed_in = extension(env) < pushed_in_below
    num_fingers_gripping = (pressing_forces(env) > MIN_PRESSING_FORCE).sum(dim=1)
    return pushed_in & (num_fingers_gripping >= min_fingers)
