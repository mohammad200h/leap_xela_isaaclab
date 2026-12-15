"""Reward terms of the syringe task. Each returns one value per environment, 
shape (num_envs,)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from leap_xela_isaaclab.assets.syringe import BARREL_RADIUS

from . import state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def closeness(distance: torch.Tensor, length_scale: float) -> torch.Tensor:
    """Turn a distance [m] into a score: 1 when touching, 
    about 0.24 at ``length_scale``, towards 0 far away."""
    return 1.0 - torch.tanh(distance / length_scale)

def fingertips_near_barrel(env:ManagerBasedRLEnv , length_scale: float) -> torch.Tensor:
    """Average closeness of the three grip fingertips to the barrel's surface. 
    Teaches the fingers to curl.
    
    Args:
            length_scale: distance at which the score has dropped to about a quarter [m].
    """
    tips = state.tip_positions(env, tuple(f"{finger}_tip" for finger in state.GRIP_FINGERS))
    needle_tip = state.point_on_barrel(env, 0.0).unsqueeze(1)
    direction = state.barrel_direction(env).unsqueeze(1)

    # Split "needle tip -> fingertip" into a part along the barrel and the rest, which is the distance to its axis.
    from_needle = tips - needle_tip
    along_barrel = (from_needle * direction).sum(dim=2, keepdim=True) * direction
    distance_to_axis = torch.linalg.norm(from_needle - along_barrel, dim=2)
    
    distance_to_surface = (distance_to_axis - BARREL_RADIUS).clamp(min=0.0)
    return closeness(distance_to_surface, length_scale).mean(dim=1)

def grip(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Share of the three grip fingers that press the housing into the palm, 0 to 1."""
    return state.share_of_fingers_gripping(env)

def thumb_near_pad(env: ManagerBasedRLEnv, length_scale: float) -> torch.Tensor:
    """Closeness of the thumb tip to the centre of the plunger's pad.

    Args:
        length_scale: distance at which the score has dropped to about a quarter [m].
    """
    thumb_tip = state.tip_positions(env, ("th_tip",))[:, 0]
    distance = torch.linalg.norm(state.pad_position(env) - thumb_tip, dim=1)
    return closeness(distance, length_scale)

def pushed_while_gripping(env: ManagerBasedRLEnv, full_extension: float) -> torch.Tensor:
    """How far the plunger is in (0 to 1), multiplied by the share of fingers gripping.

    The product is the point of the task: pushing without gripping earns nothing, 
    so the policy cannot simply shove the syringe along the palm.

    Args:
        full_extension: extension that scores 0 [m], the largest one the reset draws.
    """
    share_pushed_in = (1.0 - state.extension(env) / full_extension).clamp(0.0, 1.0)
    return share_pushed_in * state.share_of_fingers_gripping(env)


def success(env: ManagerBasedRLEnv, pushed_in_below: float, min_fingers: int) -> torch.Tensor:
    """1 on every step where the plunger is in and the housing is still gripped, else 0.

    Paid on every step, not once, so finishing early and then holding on is worth the most.
    """
    return state.is_successful(env, pushed_in_below, min_fingers).float()


def barrel_moved(
    env: ManagerBasedRLEnv, distance_from_needle: float, rest_position: tuple[float, float, float]
) -> torch.Tensor:
    """Distance of the gripped part of the barrel from where it should rest on the palm [m].

    Args:
        distance_from_needle: which point of the barrel to look at [m].
        rest_position: where that point should be, in the env's frame [m].
    """
    gripped_point = state.point_on_barrel(env, distance_from_needle) - env.scene.env_origins
    target = torch.tensor(rest_position, device=env.device)
    return torch.linalg.norm(gripped_point - target, dim=1)