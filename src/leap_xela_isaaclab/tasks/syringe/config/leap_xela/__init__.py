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

# Distillation (see distill_env_cfg.py): a student that sees only the joints, and one that also sees a depth camera.
# Train with the teacher's PPO checkpoint: isaaclab train ... --checkpoint <teacher run>/model_299.pt
DISTILLATION_STUDENTS = {
    # task id suffix: (env config class, runner config class)
    "Joints": ("LeapXelaSyringeDistillJointsEnvCfg", "LeapXelaSyringeDistillJointsRunnerCfg"),
    "Depth": ("LeapXelaSyringeDistillDepthEnvCfg", "LeapXelaSyringeDistillDepthRunnerCfg"),
}
for student_name, (env_cfg_class, runner_cfg_class) in DISTILLATION_STUDENTS.items():
    gym.register(
        id=f"LeapXelaIsaaclab-Syringe-Leap-Xela-Distill-{student_name}",
        # The NaN-safe env, plus the "What the student sees" panel under `isaaclab play --viz newton_gl`.
        entry_point="leap_xela_isaaclab.tasks.syringe.distill_env:LeapXelaSyringeDistillEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.distill_env_cfg:{env_cfg_class}",
            "default_agent": "rsl_rl",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:{runner_cfg_class}",
        },
    )

# Touch instead of privileged state (see tactile_env_cfg.py): the actor sees the joints, plus the 18 tactile pads in
# "-Tactile"; the critic sees the full state. "-Blind" is the control without the pads.
TACTILE_VARIANTS = {
    # task id suffix: (env config class, env class)
    # Tactile: the NaN-safe env, plus the "What the tactile policy feels" window under `isaaclab play --viz newton_gl`.
    "Tactile": (
        "LeapXelaSyringeTactileEnvCfg",
        "leap_xela_isaaclab.tasks.syringe.tactile_env:LeapXelaSyringeTactileEnv",
    ),
    # Blind has no pads to show: the plain NaN-safe env.
    "Blind": ("LeapXelaSyringeBlindEnvCfg", "leap_xela_isaaclab.tasks.reorient.env:LeapXelaReorientEnv"),
}
for variant_name, (env_cfg_class, env_class) in TACTILE_VARIANTS.items():
    gym.register(
        id=f"LeapXelaIsaaclab-Syringe-Leap-Xela-{variant_name}",
        entry_point=env_class,
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.tactile_env_cfg:{env_cfg_class}",
            "default_agent": "rsl_rl",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_tactile_cfg:LeapXelaSyringeTactilePPORunnerCfg",
        },
    )
