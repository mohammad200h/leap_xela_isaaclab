# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
This file mirrors ``isaaclab_tasks/core/reorient/config/allegro_hand/allegro_hand_manager_env_cfg.py``
line for line. The MDP (observations, actions, command, rewards, terminations, dt, episode length)
is inherited from ``ReorientManagerEnvBaseCfg``. This file only says *which hand*:

    fingertip_body_names, actuated_joint_names   -> observation and action terms
    goal_orientation_threshold, goal_marker_cfg  -> command term
    decimation                                   -> control rate
    scene                                        -> robot + object
    events                                       -> reset + optional domain randomization
    sim.physics                                  -> backend presets
"""

from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import clone, configclass

from isaaclab_tasks.core.reorient import mdp
from isaaclab_tasks.core.reorient.reorient_manager_env_cfg import ReorientManagerEnvBaseCfg, ReorientSceneBaseCfg
from isaaclab_tasks.utils import PresetCfg

from leap_xela_isaaclab.tasks.reorient.mdp.terminations import non_finite_state

from .leap_xela_common import (
    CUBE_CFG,
    CUBE_REST_OFFSET,
    GOAL_MARKER_OFFSET,
    GOAL_OBJECT_CFG,
    LEAP_ACTUATED_JOINT_NAMES,
    LEAP_FINGERTIP_BODY_NAMES,
    LEAP_XELA_ROBOT_CFG,
    OBJECT_OUT_OF_REACH_THRESHOLD,
    VISUALIZER_CFG,
    PhysicsCfg,
)

#########
# Scene #
#########

@configclass
class LeapXelaReorientSceneCfg(ReorientSceneBaseCfg):
    """The shared reorient scene (ground, light, 8192 envs, 0.75 m spacing) holding LEAP-XELA and its cube."""

    robot: ArticulationCfg = LEAP_XELA_ROBOT_CFG
    object: RigidObjectCfg = CUBE_CFG


##############################################################
# Events  the Allegro preset, unchanged apart from the names #
##############################################################

@configclass
class LeapXelaResetEventCfg:
    """The per-episode state reset plus a fixed friction of 1.0 set at startup; no domain randomization."""

    reset_object = EventTerm(
        func = mdp.reset_root_state_with_random_orientation,
        mode = "reset",
        params = {
            "pose_range": {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.01, 0.01)},  # [m]
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        }
    )
    reset_hand = EventTerm(
        func = mdp.reset_reorient_hand,
        mode = "reset",
        params = {
            # NOT radians: a fraction of each joint's range. Each joint moves this far from home
            # toward a random point between its limits (clamped to the limits).
            # Allegro uses 0.2. On LEAP (finger ranges ~133 deg) 0.2 curls the fingers into the
            # spawning cube and throws it out. Measured 2026-11-27, hand held still, 1 s after reset:
            #   noise 0.2  -> cube > 1 m/s in 25.6% of resets, 45% of episodes end
            #   noise 0.05 -> cube > 1 m/s in  2.9% of resets, 20% end (15% even with noise 0:
            #                 the cube rolling off a frozen palm, which a policy can learn to catch)
            "joint_position_noise": 0.05,
            "joint_velocity_noise": 0.0,  # [rad/s]
        }
    )

    # Not in Allegro: contact friction 1.0 on every hand and cube shape, set once at startup.
    # The assets carry the MJCF values (hand links/palm 0.2, fingertip pads 0.5, cube 0.3). With those,
    # rotation attempts slip and the policy learns only to hold the cube: goals per episode at iteration
    # 2000 were 0.03-0.14 (orientation error stuck ~1.65 rad). With 1.0: 0.26 / 0.22 (2 seeds), learning
    # from iteration ~500 (Allegro: 0.115 / 0.087). Restitution keeps the asset values (hand 0, cube 0.3).
    # Under presets=randomized the per-reset material terms below overwrite these at every reset.
    robot_friction = EventTerm(
        func = mdp.randomize_rigid_body_material,
        mode = "startup",
        params = {
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (1.0, 1.0),
            "dynamic_friction_range": (1.0, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 1,
        },
    )
    object_friction = EventTerm(
        func = mdp.randomize_rigid_body_material,
        mode = "startup",
        params = {
            "asset_cfg": SceneEntityCfg("object", body_names=".*"),
            "static_friction_range": (1.0, 1.0),
            "dynamic_friction_range": (1.0, 1.0),
            "restitution_range": (0.3, 0.3),
            "num_buckets": 1,
        },
    )

@configclass
class LeapXelaRandomizationEventCfg(LeapXelaResetEventCfg):
    """Randomization terms plus the reset distribution (Allegro's ranges)."""

    robot_physics_material = EventTerm(
        func = mdp.randomize_rigid_body_material,
        mode = "reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.7, 1.3),
            "dynamic_friction_range": (0.7, 1.3),
            "restitution_range": (0.0, 0.0),
            # PhysX only: draw 250 (static friction, dynamic friction, restitution) combos once at startup,
            # then give each shape a random one at every reset. Newton/MJWarp ignores this (and
            # dynamic_friction_range) and samples a fresh friction per shape at every reset.
            "num_buckets": 250,
        },
    )
    robot_scale_mass = EventTerm(
        func = mdp.randomize_rigid_body_mass,
        mode = "reset",
        params = {
            "asset_cfg":SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.95, 1.05),
            "operation": "scale",
        }
    )
    robot_joint_stiffness_and_damping = EventTerm(
        func = mdp.randomize_actuator_gains,
        mode = "reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "stiffness_distribution_params": (0.3, 3.0),  # LEAP default kp: 3.0, same as Allegro
            "damping_distribution_params": (0.75, 1.5),  # LEAP default kd: 0.2 (Allegro: 0.1)
            "operation": "scale",
            # How the stiffness/damping multipliers are drawn. Log-uniform = uniform in log space, so
            # *ratios* are equally likely: "3x softer" is as likely as "3x stiffer".
            #
            # Why it matters for stiffness (0.3, 3.0), where 1.0 = LEAP's default kp:
            #
            #   multiplier drawn            plain uniform   log-uniform
            #   < 1   (softer than default)      26%            52%
            #   < 0.5 (much softer)               7%            22%
            #   > 2   (much stiffer)             37%            18%
            #
            # With plain uniform, ~3/4 of samples would be stiffer than default (1.0 -> 3.0 is a much
            # longer stretch of the number line than 0.3 -> 1.0), so training would mostly see an
            # over-stiff hand and rarely a soft one. Log-uniform centres the samples on the default:
            # we don't know whether the real hand is softer or stiffer than sim, so both directions
            # get equal weight.
            #
            # What it does to the policy: kp/kd are the gains of the joint PD controller that pulls
            # each joint toward the policy's target angle.
            #   - soft draw (e.g. x0.4): fingers lag the target, sag under contact, grip weaker -> cube
            #     can slip.
            #   - stiff draw (e.g. x2.5): fingers snap to the target and push hard; small action
            #     changes produce large forces.
            #   - damping varies how quickly the joint settles near the target.
            # The policy never observes these gains, so it has to learn motions that reorient the cube
            # on both a soft and a stiff hand (e.g. correcting for lag using the observed joint
            # positions instead of assuming each command lands exactly). The goal: when the real LEAP
            # motors behave differently from sim, the policy has already trained on a hand like that.
            #
            # For damping (0.75, 1.5) the range is narrow, so log-uniform and uniform give nearly the
            # same samples; the choice mainly matters for stiffness's wide range.
            "distribution": "log_uniform",
        },
    )

    # -- object
    object_physics_material = EventTerm(
        func = mdp.randomize_rigid_body_material,
        mode = "reset",
        params = {
            "asset_cfg": SceneEntityCfg("object", body_names=".*"),
            "static_friction_range": (0.7, 1.3),
            "dynamic_friction_range": (0.7, 1.3),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 250,
        }
    )
    object_scale_mass = EventTerm(
        func = mdp.randomize_rigid_body_mass,
        mode = "reset",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "mass_distribution_params": (0.4, 1.6),
            "operation": "scale",
        },
    )

@configclass
class LeapXelaEventPresetCfg(PresetCfg):
    """``presets=randomized`` adds the domain-randomization terms to the episode reset."""

    randomized = LeapXelaRandomizationEventCfg()
    reset_only = LeapXelaResetEventCfg()
    default = reset_only


###############
# Environment #
###############

@configclass
class LeapXelaReorientEnvCfg(ReorientManagerEnvBaseCfg):
    """Core manager-based reorientation task with the LEAP-XELA hand."""

    fingertip_body_names = LEAP_FINGERTIP_BODY_NAMES
    actuated_joint_names = LEAP_ACTUATED_JOINT_NAMES
    goal_orientation_threshold = 0.2  # [rad], same as Allegro
    goal_marker_cfg = GOAL_OBJECT_CFG
    decimation = 4  # dt = 1/120 (from the base) -> 30 Hz control, same as Allegro

    scene: LeapXelaReorientSceneCfg = LeapXelaReorientSceneCfg()
    # ``presets=randomized`` adds the domain-randomization terms
    events: LeapXelaEventPresetCfg = LeapXelaEventPresetCfg()

    def __post_init__(self):
        super().__post_init__()
        # hand-specific geometry: where the cube rests, where the goal cube is drawn, when the cube is "gone"
        self.commands.object_pose.init_pos_offset = CUBE_REST_OFFSET
        self.commands.object_pose.marker_pos_offset = GOAL_MARKER_OFFSET
        self.terminations.object_out_of_reach.params["threshold"] = OBJECT_OUT_OF_REACH_THRESHOLD
        # Not in Allegro: end the episode of an env whose physics went NaN (rare MJWarp blow-up, which
        # otherwise stops the whole run). time_out=True -> PPO treats it as cut off, not as a real ending.
        # The blow-up step's reward is set to 0 by NanSafeRewardManager (tasks/reorient/env.py).
        self.terminations.non_finite_state = DoneTerm(func=non_finite_state, time_out=True)
        # simulation settings
        self.sim.physics = PhysicsCfg()

    def play_mode(self) -> None:
        """The base frames an Allegro hand; point the camera at LEAP instead."""
        super().play_mode()
        self.sim.default_visualizer_cfg = clone(VISUALIZER_CFG)