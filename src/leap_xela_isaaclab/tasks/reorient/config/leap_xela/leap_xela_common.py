
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from isaaclab.physics import PhysxAutoCfg
from isaaclab.utils import configclass, replace
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.utils import PresetCfg

from leap_xela_isaaclab.assets.cube import CUBE_CFG as _CUBE_CFG
from leap_xela_isaaclab.assets.cube import CUBE_SPAWN_POS, GOAL_DISPLAY_POS, GOAL_MARKER_CFG
from leap_xela_isaaclab.assets.leap_xela import FINGERTIP_BODY_NAMES, JOINT_NAMES, LEAP_XELA_CFG

##########
# Assets #
##########

# Task-specific robot cfg derived from LEAP_XELA_CFG.
# `replace(cfg, **changes)` (isaaclab.utils, a wrapper over dataclasses.replace) returns a NEW
# copy of `cfg` with only the given fields swapped; LEAP_XELA_CFG itself is left untouched.
#   - prim_path: {ENV_REGEX_NS} expands to /World/envs/env_.*, so every parallel env gets
#     its own robot at /World/envs/env_<i>/Robot.
#   - spawn: nested replace -> copy the spawn (USD) cfg and swap only `rigid_props`; usd_path,
#     articulation_props, etc. are kept.
# Caveat: `rigid_props` is replaced as a WHOLE object, not merged. Any field set in
# LEAP_XELA_CFG.spawn.rigid_props but not repeated here falls back to its default. (Today the
# base only sets disable_gravity and max_depenetration_velocity, so nothing is lost.)
LEAP_XELA_ROBOT_CFG = replace(
    LEAP_XELA_CFG,
    prim_path="{ENV_REGEX_NS}/Robot",
    # Gravity OFF on the hand links (the cube still has gravity, see assets/cube.py).
    # Same choice as ALLEGRO_HAND_CFG: the fingers do not fight gravity, so the weak PD drives
    # (kp=3, 0.22 N·m) only have to move the fingers and the cube. Lesson 05's parity checks use
    # LEAP_XELA_CFG directly and keep gravity on.
    #
    # Why this is not as unrealistic as it looks: on real hardware, the fingers do not sag
    # under their own weight, because the low-level controller holds them on target:
    #   - Allegro: has TRUE gravity compensation. Its torque-controlled motors get a feedforward
    #     term from a link model (Wonik's BHand library) that cancels each link's weight.
    #   - LEAP (our hand): has NO gravity compensation. Each Dynamixel runs a stiff position PID
    #     (kp ~600-800 in Dynamixel units, with a current limit), so the light links cause only a
    #     small tracking error. Same visible result, but it comes from high gain, not from a model.
    # The sim gains above are tuned for the sim, not the real servos. With gravity on and kp=3,
    # the fingers would droop below their targets by an amount that depends on the hand's pose,
    # which the real hand does not do. Turning gravity off models "joints reach their targets".
    #
    # Assumption to check on the real LEAP-XELA (the XELA sensors and cables add weight at the
    # fingertips): command the same joint targets with the hand held in a few orientations and
    # read back the joint positions. If they differ by less than about 1 degree, this
    # approximation holds. If not, turn gravity on and use joint gains and effort limits
    # identified from the real Dynamixels. Do not turn gravity on while keeping kp=3.
    spawn=replace(
        LEAP_XELA_CFG.spawn,
        rigid_props=PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=1000.0),
    ),
)
"""LEAP-XELA hand as the core reorient scene's ``robot``."""

CUBE_CFG = replace(_CUBE_CFG, prim_path="{ENV_REGEX_NS}/object")
"""The core reorient scene calls the manipulated asset ``object``; every core term defaults to that name."""

# Goal cube: ONE prim, but one visible goal cube PER ENV.
# Unlike the robot and the cube (cloned per env via {ENV_REGEX_NS}), this is a
# VisualizationMarkers at a single path (/Visuals/goal_cube): no physics, no collisions, only
# drawn. Under the hood it is a USD PointInstancer: one prototype mesh, drawn N times at N poses.
# The reorient command term (isaaclab_tasks/core/reorient/mdp/commands.py) creates it once and
# each step calls visualize(translations=(num_envs, 3), orientations=(num_envs, 4)), so each env
# shows its own target orientation, placed at fixed_marker_pos + env origin (if set) or at
# goal pos + marker_pos_offset.
# Why a marker and not a rigid body: the goal is only a target orientation, so nothing needs to
# touch it. N cloned rigid bodies would cost PhysX time (and need collision filtering) for nothing.
GOAL_OBJECT_CFG = GOAL_MARKER_CFG
"""Goal cube marker (visual only), drawn by the core ``ReorientCommand``."""


LEAP_FINGERTIP_BODY_NAMES = FINGERTIP_BODY_NAMES
LEAP_ACTUATED_JOINT_NAMES = JOINT_NAMES

####################################################################################
# Numbers that depend on where this hand holds the cube (all in the env frame) [m] #
####################################################################################

CUBE_REST_OFFSET = (0.01, 0.0, -0.02)
"""Goal position = cube spawn pose + this offset.

The core command uses the object's *default* pose plus ``init_pos_offset`` as the position goal
(Allegro: ``(0, 0, -0.04)``, the drop from spawn to resting in the palm). For LEAP, Lesson 06's drop
test gives spawn (0.10, 0, 0.05) -> rest (0.1116, 0, 0.0283) in the hand frame, so about (+0.01, 0, -0.02).
"""

_GOAL_POS = tuple(p + d for p, d in zip(CUBE_SPAWN_POS, CUBE_REST_OFFSET))  # (0.11, 0.0, 0.28)
GOAL_MARKER_OFFSET = tuple(round(d - g, 4) for d, g in zip(GOAL_DISPLAY_POS, _GOAL_POS))
"""Goal-cube display offset from the in-hand goal position, so the marker sits beside the hand."""

OBJECT_OUT_OF_REACH_THRESHOLD = 0.12
"""Cube-to-goal distance that ends the episode.

Allegro uses 0.24 with its goal 0.52 m above the ground. LEAP's goal is only 0.28 m up, so a cube
lying on the ground would sit right at 0.24 and the episode might never end. 0.12 m (about three
cube widths, halfway to the floor) keeps the same meaning: "the cube has left the hand".
"""

VISUALIZER_CFG = VisualizerCfg(eye=(0.935, -0.825, 0.58), lookat=(0.485, -0.375, 0.28), focal_length=35.0)
"""Play-mode camera. A first guess (env origin assumed at (0.375, -0.375) in the 50-env grid): adjust it."""

####################
# Physics backends #
####################

@configclass
class PhysicsCfg(PresetCfg):
    """Allegro's backend presets, with MJWarp njmax raised 80 -> 250 for LEAP.

    Measured 2026-11-27 (random policy, 4k-16k envs): MJWarp requested up to njmax=190, so the
    earlier 120 overflowed ("nefc overflow"), and overflowing silently drops constraints. 250 leaves
    margin for a trained policy that grips the cube. nconmax=70 never overflowed. If the log shows
    "nefc overflow - please increase njmax to N", raise njmax above N."""

    isaacsim_physx = PhysxCfg(
        # PhysX only adds restitution (bounce) to a contact whose relative normal speed is above
        # this value in m/s. Slower contacts are treated as perfectly inelastic. 0.2 m/s keeps
        # gentle finger-cube contacts from jittering while hard impacts can still bounce.
        bounce_threshold_velocity = 0.2,
    )
    newton_mjwarp = NewtonCfg(
        solver_cfg = MJWarpSolverCfg(
            integrator = "implicitfast",
            njmax = 250,
            nconmax = 70,
            impratio = 10.0,
            cone = "elliptic",
            # Re-import the Newton state into MJWarp's Data every 2 solver substeps instead of every one,
            # to save time. Resets are still synced right away for the reset envs. 1 = sync every
            # substep (default), 0 = never after init. Same value as the core Shadow Hand task.
            update_data_interval = 2
        ),
        # Split each physics step (sim.dt) into 2 MJWarp solver substeps of dt/2 each: more stable
        # contacts at twice the solver cost. With update_data_interval = 2 above, the state import
        # then happens once per physics step.
        num_substeps = 2,
    )
    ovphysx = OvPhysxCfg()
    physx = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    default = newton_mjwarp

