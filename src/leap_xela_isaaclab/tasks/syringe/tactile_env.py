# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The env class of the Tactile syringe task: the reorient task's NaN-safe env, plus the "What the tactile policy
feels" window.

The window (tactile_view.py) appears only when a Newton GL viewer window is open, e.g. under ``isaaclab play
--viz newton_gl``. In training without a window, each step costs one loop over an empty list of visualizers.
"""

from __future__ import annotations

from leap_xela_isaaclab.tasks.reorient.env import LeapXelaReorientEnv

from .tactile_view import TactileViewPanel


class LeapXelaSyringeTactileEnv(LeapXelaReorientEnv):
    """``LeapXelaReorientEnv`` that hands each step's observations to a :class:`TactileViewPanel`."""

    def load_managers(self):
        super().load_managers()
        # Here, not in __init__: the panel reads the observation manager's term layout, which exists from now on.
        self.tactile_view = TactileViewPanel(self)

    def step(self, action):
        step_result = super().step(action)
        # step() returns (observations, rewards, terminated, truncated, extras).
        self.tactile_view.show(step_result[0])
        return step_result
