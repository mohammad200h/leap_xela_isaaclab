# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""``ManagerBasedRLEnv`` with one change: a NaN reward from a blown-up env becomes 0.

Why: in one ``env.step()`` the order is terminations -> rewards -> reset -> observations. When an env's
physics goes NaN, the ``non_finite_state`` termination ends its episode, but the rewards are computed
before the reset, from the NaN state. RSL-RL's ``check_nan`` would stop the run on that NaN reward, and
it would also turn the ``Episode_Reward/*`` logs into NaN. Setting that one step's reward to 0 avoids
both. No real state exists at that step to score, so 0 is the only reward that invents nothing. The
earlier steps of the episode keep their real rewards.
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import RewardManager


class NanSafeRewardManager(RewardManager):
    """``RewardManager.compute`` (isaaclab/managers/reward_manager.py) plus one ``nan_to_num_`` line."""

    def compute(self, dt: float) -> torch.Tensor:
        for term_idx, term_cfg in enumerate(self._term_cfgs):
            if term_cfg.weight == 0.0:
                self._step_reward[:, term_idx] = 0.0
                continue
            value = term_cfg.func(self._env, **term_cfg.params)
            step_reward = self._step_reward[:, term_idx]
            if isinstance(value, torch.Tensor) and value.shape == step_reward.shape:
                torch.mul(value, term_cfg.weight, out=step_reward)
            else:
                step_reward[:] = value * term_cfg.weight
        # the only addition: a blown-up env gets 0 for this step (all terms, not only the ones that came out
        # NaN). "Blown up" = any term non-finite, or the non_finite_state termination fired this step.
        blown_up = ~torch.isfinite(self._step_reward).all(dim=1)
        if "non_finite_state" in self._env.termination_manager.active_terms:
            blown_up |= self._env.termination_manager.get_term("non_finite_state")
        self._step_reward[blown_up] = 0.0
        torch.sum(self._step_reward, dim=1, out=self._reward_buf).mul_(dt)
        self._episode_sum_buf.add_(self._step_reward, alpha=dt)
        return self._reward_buf


class LeapXelaReorientEnv(ManagerBasedRLEnv):
    """The core manager-based env, with ``NanSafeRewardManager`` in place of ``RewardManager``."""

    def load_managers(self):
        super().load_managers()
        self.reward_manager = NanSafeRewardManager(self.cfg.rewards, self)
