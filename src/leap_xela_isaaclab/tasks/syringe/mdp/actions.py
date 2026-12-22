"""Action terms of the syringe task."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.joint_actions_to_limits import EMAJointPositionToLimitsAction
from isaaclab.utils.buffers import DelayBuffer

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .actions_cfg import DelayedEMAJointPositionToLimitsActionCfg


class DelayedEMAJointPositionToLimitsAction(EMAJointPositionToLimitsAction):
    """The task's usual smoothed joint targets, reaching the motors a random number of control steps late.

    What happens every control step, in order:
      1. The policy's action is mapped onto the joint limits and smoothed (EMA), exactly as in the parent class.
      2. The smoothed targets go into a delay line. What comes out, and goes to the motors, are the targets of
         ``lag`` steps ago.

    This models the time between the policy's decision and the motors acting on it (USB, the Dynamixel bus, the
    control loop on the real computer). Each env draws its own ``lag``, from 0 to ``cfg.max_delay_steps``, at
    every reset and keeps it for the whole episode, as a real setup has a roughly fixed delay.

    The smoothing stays ahead of the delay on purpose: on the real hand the smoothing runs on the computer, before
    the targets are sent, so it starts each step from the last target it *sent*, not from the one that already
    reached the motors.

    Until an env has ``lag`` steps of history after a reset, it gets its oldest target since that reset, never one
    from the previous episode.
    """

    cfg: DelayedEMAJointPositionToLimitsActionCfg

    def __init__(self, cfg: DelayedEMAJointPositionToLimitsActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        if cfg.max_delay_steps < 0:
            raise ValueError(f"max_delay_steps is a number of control steps and cannot be negative: got {cfg.max_delay_steps}")
        # hold_prob=1.0: the buffer draws one lag per env at every reset and holds it for the whole episode.
        self._target_delay = DelayBuffer(
            history_length=cfg.max_delay_steps, batch_size=env.num_envs, device=self.device, hold_prob=1.0
        )

    @property
    def delay_steps(self) -> torch.Tensor:
        """Delay of each env in control steps, shape (num_envs,)."""
        return self._target_delay.time_lags

    def process_actions(self, actions: torch.Tensor):
        # 1. Map onto the joint limits and smooth.
        super().process_actions(actions)

        # 2. Send the smoothed targets through the delay line. [:] writes in place, because apply_actions reads
        #    the same tensor at every physics step of this control step.
        self._processed_actions[:] = self._target_delay.compute(self._processed_actions)

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> None:
        super().reset(env_ids)
        # Clears the history of these envs and draws their new lag.
        self._target_delay.reset(env_ids)
