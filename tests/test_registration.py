# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import leap_xela_isaaclab.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    expected = {
        "LeapXelaIsaaclab-Reorient-Leap-Xela": {
            "entry_point": "leap_xela_isaaclab.tasks.reorient.env:LeapXelaReorientEnv",
            "env_cfg_entry_point": "leap_xela_isaaclab.tasks.reorient.config.leap_xela.env_cfg:LeapXelaReorientEnvCfg",
            "default_agent": "rsl_rl",
        },
        "LeapXelaIsaaclab-Reorient-Leap-Xela-Touch": {
            "entry_point": "leap_xela_isaaclab.tasks.reorient.env:LeapXelaReorientEnv",
            "env_cfg_entry_point": "leap_xela_isaaclab.tasks.reorient.config.leap_xela.touch_env_cfg:LeapXelaTouchReorientEnvCfg",
            "default_agent": "rsl_rl",
        },
    }

    for task_id, expected_values in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == expected_values["entry_point"]
        assert spec.kwargs["env_cfg_entry_point"] == expected_values["env_cfg_entry_point"]
        if "default_agent" in expected_values:
            assert spec.kwargs["default_agent"] == expected_values["default_agent"]
