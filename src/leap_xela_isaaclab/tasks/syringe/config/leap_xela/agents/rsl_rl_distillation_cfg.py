"""Distillation settings for the syringe task: a frozen PPO teacher, and a student that learns to copy it.

How rsl_rl's distillation works (DAgger):
  1. The STUDENT acts in the envs, so it visits the states its own mistakes lead to.
  2. In every visited state the TEACHER says what it would have done.
  3. The student is trained to output the teacher's action there (mean squared error).

Plain imitation from teacher-driven episodes fails in a way this avoids: the student's first small mistake takes
it into states the teacher never visited, and there it has no examples to learn from.
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlCNNModelCfg,
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
    RslRlRNNModelCfg,
)


from leap_xela_isaaclab.tasks.reorient.config.leap_xela.agents.rsl_rl_ppo_cfg import LeapXelaReorientPPORunnerCfg


TEACHER_CFG = RslRlMLPModelCfg(
    # The PPO actor with its actions clipped to [-1, 1], as the env clips them: see clipped_teacher.py.
    class_name=f"{__package__}.clipped_teacher:ClippedMLPModel",
    # Must match the PPO actor the teacher checkpoint was trained with, or its weights will not load.
    hidden_dims=LeapXelaReorientPPORunnerCfg().actor.hidden_dims,
    activation=LeapXelaReorientPPORunnerCfg().actor.activation,
    # The checkpoint holds the input normalizer PPO fitted; without it the teacher sees unscaled inputs.
    obs_normalization=True,
    # The teacher's labels are its noise-free actions (rsl_rl asks for the deterministic output); the noise level
    # stored in the checkpoint is loaded but never used.
    distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.0),
)
"""The PPO actor of the syringe task, read from its checkpoint and kept frozen."""

STUDENT_NOISE = 0.1
"""Standard deviation of the noise on the student's actions while it collects data (action units, -1 to 1).
A little noise shows it states next to its own path, where it learns how to get back."""


@configclass
class LeapXelaSyringeDistillJointsRunnerCfg(RslRlDistillationRunnerCfg):
    """Teacher sees ``policy`` (privileged), the student only ``student`` (joints). The student has memory (GRU)."""

    num_steps_per_env = 32
    max_iterations = 300
    save_interval = 50
    experiment_name = "leap_xela_syringe_distill"
    obs_groups = {"student": ["student"], "teacher": ["policy"]}
    clip_actions = 1.0
    teacher = TEACHER_CFG
    student = RslRlRNNModelCfg(
        hidden_dims=[256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=STUDENT_NOISE),
        # A memory, so the student can work out from how the joints move what it cannot see: whether the
        # fingers press on something, and how far the thumb has pushed.
        rnn_type="gru",
        rnn_hidden_dim=256,
        rnn_num_layers=1,
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=2,
        learning_rate=1.0e-3,
        # Training unrolls the GRU over this many steps; it must not exceed num_steps_per_env.
        gradient_length=16,
        max_grad_norm=1.0,
    )

@configclass
class LeapXelaSyringeDistillDepthRunnerCfg(LeapXelaSyringeDistillJointsRunnerCfg):
    """The student also sees the palm camera, through a CNN. No GRU: rsl_rl's CNN model has no memory, so the env
    stacks the last few images instead (FRAMES_STACKED in distill_env_cfg.py)."""

    obs_groups = {"student": ["student", "student_depth"], "teacher": ["policy"]}
    student = RslRlCNNModelCfg(
        hidden_dims=[256, 128],
        activation="elu",
        # Normalizes only the 1-D groups (the joints); the depth image is already 0 to 1.
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=STUDENT_NOISE),
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            # 64x64 -> 31x31 -> 14x14 -> 6x6 (kernel 4, stride 2, no padding), then flattened: 32 x 6 x 6 = 1152 numbers.
            output_channels=[16, 32, 32],
            kernel_size=4,
            stride=2,
            activation="elu",
            flatten=True,
        ),
    )
