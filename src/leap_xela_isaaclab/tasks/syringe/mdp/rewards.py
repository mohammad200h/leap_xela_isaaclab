"""Reward terms of the syringe task. Each returns one value per environment, 
shape (num_envs,)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg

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


def thumb_near_pad_while_gripping(env: ManagerBasedRLEnv, length_scale: float) -> torch.Tensor:
    """:func:`thumb_near_pad`, multiplied by the share of fingers gripping.

    Stage gating: reaching for the plunger only pays once the hand holds the housing. Without the gate the
    thumb heads for the pad from the first step, and an open hand lets that reach shove the syringe along.

    Args:
        length_scale: distance at which the score has dropped to about a quarter [m].
    """
    return thumb_near_pad(env, length_scale) * state.share_of_fingers_gripping(env)


class PlungerDepthRecordWhileGripping(ManagerTermBase):
    """Pays for each new depth record of the plunger, once, scaled by the share of fingers gripping.

    What happens on every step:
      1. Compare the plunger's extension with the smallest extension (deepest push) so far in this episode.
      2. The amount by which it beat that record is the step's progress; the record moves to the new depth
         whether or not the hand was gripping.
      3. Pay that progress times the share of fingers gripping.

    Why a record and not the plunger's state: this pays for progress, so it can only ever pay out once per
    episode, and there is nothing to farm. And because the record moves even when nothing is paid, pushing
    the plunger in before the fingers close spends the reward for good: the plunger cannot be pulled back
    out to earn it again. That is what makes "grip first, then push" the better order.

    The progress is returned as a rate (share of the stroke per second): Isaac Lab multiplies every reward by
    the control step, so over a whole episode the term adds up to ``weight`` x (share of the stroke pushed in
    while gripping).

    Params:
        full_extension: extension that counts as "not pushed at all" [m], the largest one the reset draws.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.deepest_extension = state.extension(env).clone()

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> None:
        # The reward manager resets its terms after the reset events, so this already reads the new episode's
        # plunger extension.
        if env_ids is None:
            env_ids = slice(None)
        self.deepest_extension[env_ids] = state.extension(self._env)[env_ids]

    def __call__(self, env: ManagerBasedRLEnv, full_extension: float) -> torch.Tensor:
        # 1-2. Progress beyond the record, then move the record.
        current_extension = state.extension(env)
        progress = (self.deepest_extension - current_extension).clamp(min=0.0)
        self.deepest_extension = torch.minimum(self.deepest_extension, current_extension)

        # 3. Paid only for the gripped share, as a rate.
        share_of_stroke_per_second = progress / full_extension / env.step_dt
        return share_of_stroke_per_second * state.share_of_fingers_gripping(env)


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


def housing_speed(env: ManagerBasedRLEnv, lever_arm: float) -> torch.Tensor:
    """How fast the housing slides or turns on the palm [m/s].

    Steps:
    1. Sliding: speed of the housing's centre of mass along the palm. Vertical speed is left out, because at
       every reset the syringe is dropped onto the palm and falls no matter what the policy does.
    2. Turning: angular speed times ``lever_arm``, which is how fast the barrel's ends move. Spin about the
       barrel's own axis is left out: the barrel is round, so rolling it in place does not move it.
    3. The two are added as vectors would be: sqrt(sliding² + turning²).

    Paid at every step, gripped or not. A trained policy that is not watched for this pushes the plunger in
    before the fingers close, and the thumb then shoves the whole syringe along the palm at about 45 mm/s.

    The speed is not squared: a squared penalty strong enough to stop that slide would cost hundreds per step
    for an accidental knock while the policy is still learning to grasp.

    Args:
        lever_arm: distance from the centre of the barrel to its ends [m].
    """
    housing = env.scene["syringe"].data

    # 1. Sliding along the palm.
    sliding_velocity = housing.root_com_lin_vel_w.torch[:, :2]
    sliding_speed_squared = (sliding_velocity**2).sum(dim=1)

    # 2. Turning, without the roll about the barrel's axis.
    angular_velocity = housing.root_com_ang_vel_w.torch
    barrel_axis = state.barrel_direction(env)
    roll = (angular_velocity * barrel_axis).sum(dim=1, keepdim=True) * barrel_axis
    turning_speed_squared = ((angular_velocity - roll) ** 2).sum(dim=1) * lever_arm**2

    # 3.
    return torch.sqrt(sliding_speed_squared + turning_speed_squared)
