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

# Reward design for "grip first, then push" (see reward_design_env_cfg.py). All logged under
# logs/rsl_rl/leap_xela_syringe_design/. "-Control" is the base task with that log folder.
DESIGN_VARIANTS = {
    # task id suffix: env config class
    "Control": "env_cfg:LeapXelaSyringeEnvCfg",
    "Gated": "reward_design_env_cfg:LeapXelaSyringeGatedEnvCfg",
    "GatedHousing": "reward_design_env_cfg:LeapXelaSyringeGatedHousingEnvCfg",
    "Curriculum": "reward_design_env_cfg:LeapXelaSyringeCurriculumEnvCfg",
}
for variant_name, env_cfg_name in DESIGN_VARIANTS.items():
    gym.register(
        id=f"LeapXelaIsaaclab-Syringe-Leap-Xela-Design-{variant_name}",
        entry_point="leap_xela_isaaclab.tasks.reorient.env:LeapXelaReorientEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{env_cfg_name}",
            "default_agent": "rsl_rl",
            "rsl_rl_cfg_entry_point": f"{__name__}.reward_design_env_cfg:LeapXelaSyringeDesignPPORunnerCfg",
        },
    )
