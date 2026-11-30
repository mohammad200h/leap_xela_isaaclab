# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class LeapXelaReorientPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Copy of the core ``AllegroHandManagerPPORunnerCfg`` except for the experiment name, ``clip_actions``,
    ``entropy_coef`` (0.002 -> 0.001) and ``gamma`` (0.998 -> 0.99).

    Chosen by a 2000-iteration sweep (2026-11-28/29, goals per episode at iteration 2000):
      entropy_coef 0.002 -> action std runs away (1.0 -> 2.8 by iteration 2000, 3.9 by 4000)
      entropy_coef 0     -> std collapses to 0.2, exploration stops, no learning (0.013)
      entropy_coef 0.001 -> std stays 0.8-1.3 (all 8 runs)
      gamma 0.99 vs 0.998 (with entropy_coef 0.001): mean 0.073 vs 0.055 over seeds
    Together with friction 1.0 (env_cfg.py): 0.26 / 0.22 (2 seeds), Allegro 0.115 / 0.087."""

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
        # Gaussian exploration noise, starting at std 1.0. No std_range cap: RSL-RL clamps the std, and
        # clamp has zero gradient past the limit, so a cap at init_std froze the std at 1.0 for a whole run.
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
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
        entropy_coef=0.001,  # Allegro: 0.002 (see class docstring)
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,  # Allegro: 0.998 (see class docstring)
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
