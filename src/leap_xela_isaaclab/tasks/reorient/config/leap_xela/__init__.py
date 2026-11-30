# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="LeapXelaIsaaclab-Reorient-Leap-Xela",
    entry_point="leap_xela_isaaclab.tasks.reorient.env:LeapXelaReorientEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:LeapXelaReorientEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LeapXelaReorientPPORunnerCfg",
    },
)

# Lesson 12: the same task with XELA fingertip touch (4 fingertips x 24 taxels) in the policy observation.
gym.register(
    id="LeapXelaIsaaclab-Reorient-Leap-Xela-Touch",
    entry_point="leap_xela_isaaclab.tasks.reorient.env:LeapXelaReorientEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.touch_env_cfg:LeapXelaTouchReorientEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.touch_env_cfg:LeapXelaTouchPPORunnerCfg",
    },
)

# Lessons 13-16: Success Guided Sampling (arXiv:2610.12465). Same env class as the base task; only the command
# term differs (see sgs_env_cfg.py). Both need the bank: build it once with scripts/sgs/make_bank.py.
gym.register(
    id="LeapXelaIsaaclab-Reorient-Leap-Xela-SGS",
    entry_point="leap_xela_isaaclab.tasks.reorient.env:LeapXelaReorientEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.sgs_env_cfg:LeapXelaSGSReorientEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.sgs_env_cfg:LeapXelaSGSPPORunnerCfg",
    },
)

# The paper's baseline: the same bank, every configuration equally likely.
gym.register(
    id="LeapXelaIsaaclab-Reorient-Leap-Xela-SGS-BankUniform",
    entry_point="leap_xela_isaaclab.tasks.reorient.env:LeapXelaReorientEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.sgs_env_cfg:LeapXelaBankUniformReorientEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.sgs_env_cfg:LeapXelaBankUniformPPORunnerCfg",
    },
)
