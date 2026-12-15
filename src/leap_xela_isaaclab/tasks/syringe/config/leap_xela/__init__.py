"""Registers the syringe task with Gymnasium."""

import gymnasium as gym

from . import agents

gym.register(
    id="LeapXelaIsaaclab-Syringe-Leap-Xela",
    # The reorient task's env class: the standard manager-based env, plus a guard against NaN rewards.
    entry_point="leap_xela_isaaclab.tasks.reorient.env:LeapXelaReorientEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:LeapXelaSyringeEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LeapXelaSyringePPORunnerCfg",
    },
)
