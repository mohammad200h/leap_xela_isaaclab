"""Termination terms of the syringe task. Each returns one True/False per environment, shape (num_envs,)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from . import rewards

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def syringe_left_palm(
    env: ManagerBasedRLEnv,
    max_distance: float,
    distance_from_needle: float,
    rest_position: tuple[float, float, float],
) -> torch.Tensor:
    """True once the gripped part of the barrel is more than ``max_distance`` [m] from its resting place.

    See :func:`rewards.barrel_moved` for the other arguments.
    """
    return rewards.barrel_moved(env, distance_from_needle, rest_position) > max_distance

