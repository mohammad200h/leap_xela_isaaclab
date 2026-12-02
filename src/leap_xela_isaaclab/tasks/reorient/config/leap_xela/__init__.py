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

# Reward engineering: the base task with one change each (see reward_variants_env_cfg.py), 2000 iterations,
# all logged under logs/rsl_rl/leap_xela_reorient_reward/. "-Control" is the base task with the same run
# length and log folder, to compare the variants against.
REWARD_VARIANTS = {
    # task id suffix: (env config, agent config), both in reward_variants_env_cfg.py unless prefixed
    "Control": ("env_cfg:LeapXelaReorientEnvCfg", "LeapXelaRewardExperimentPPORunnerCfg"),
    "DropPenalty": ("reward_variants_env_cfg:LeapXelaDropPenaltyEnvCfg", "LeapXelaRewardExperimentPPORunnerCfg"),
    "Gamma0995": ("env_cfg:LeapXelaReorientEnvCfg", "LeapXelaGamma0995PPORunnerCfg"),
    "Smooth": ("reward_variants_env_cfg:LeapXelaSmoothEnvCfg", "LeapXelaRewardExperimentPPORunnerCfg"),
    "Closeness": ("reward_variants_env_cfg:LeapXelaClosenessEnvCfg", "LeapXelaRewardExperimentPPORunnerCfg"),
}
for variant_name, (env_cfg_name, agent_cfg_name) in REWARD_VARIANTS.items():
    gym.register(
        id=f"LeapXelaIsaaclab-Reorient-Leap-Xela-Reward-{variant_name}",
        entry_point="leap_xela_isaaclab.tasks.reorient.env:LeapXelaReorientEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{env_cfg_name}",
            "default_agent": "rsl_rl",
            "rsl_rl_cfg_entry_point": f"{__name__}.reward_variants_env_cfg:{agent_cfg_name}",
        },
    )

# Cube start: the cube lies flat on a random face, square to the hand, instead of a fully random orientation,
# which tips 24% of cubes off the palm within 1 s of reset (see cube_start_env_cfg.py).
gym.register(
    id="LeapXelaIsaaclab-Reorient-Leap-Xela-FlatStart",
    entry_point="leap_xela_isaaclab.tasks.reorient.env:LeapXelaReorientEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cube_start_env_cfg:LeapXelaFlatStartEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.cube_start_env_cfg:LeapXelaCubeStartPPORunnerCfg",
    },
)
