# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class LeapXelaReorientPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Copy of the core ``AllegroHandManagerPPORunnerCfg`` except for the experiment name and two guards
    (``clip_actions`` and ``std_range``) added after the first LEAP run's action std ran away (1.0 -> 2.8
    over 700 iterations, ending in NaN observations)."""

    num_steps_per_env = 24
    max_iterations = 5000
    save_interval = 50
    experiment_name = "leap_xela_reorient"
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    # The env clamps joint targets to [-1, 1] anyway. Clipping here as well keeps the raw actions fed
    # back through the `last_action` observation and the action_l2 penalty bounded.
    clip_actions = 1.0
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        # Cap the exploration std at 1.0: actions are clamped to [-1, 1], so a larger std only makes
        # the fingers bang between joint limits, and the entropy bonus pushes it up for free.
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_range=(1e-6, 1.0)),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.998,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
