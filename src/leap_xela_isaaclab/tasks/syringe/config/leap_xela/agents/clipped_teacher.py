"""The teacher for distillation: the PPO actor, with its actions clipped to what the env actually applies."""

from __future__ import annotations

import torch
from rsl_rl.models import MLPModel

ACTION_LIMIT = 1.0
"""The env clips every action to [-ACTION_LIMIT, ACTION_LIMIT] (``clip_actions`` in the runner configs)."""


class ClippedMLPModel(MLPModel):
    """An MLP policy whose output is clipped to [-ACTION_LIMIT, ACTION_LIMIT].

    Why: PPO never sees its actions clipped, so the syringe teacher's raw outputs go far past the limits (about a
    third of them, up to 6.5, measured 2026-12-22). The env clips them, so 1.0 and 6.5 move the joint the same
    way. As distillation labels, though, the unclipped values make the student chase differences that never reach
    the motors, and they dominate the squared error.
    """

    def forward(self, *args, **kwargs) -> torch.Tensor:
        return super().forward(*args, **kwargs).clamp(-ACTION_LIMIT, ACTION_LIMIT)