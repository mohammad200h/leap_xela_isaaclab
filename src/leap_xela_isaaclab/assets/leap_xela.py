
"""
MuJoCo -> Isaac Lab mapping of the actuator/joint model (from the MJCF ``leapXELA`` default class):

=====================================  ======================================
MJCF                                   Isaac Lab ``ImplicitActuatorCfg``
=====================================  ======================================
``<position kp="3.0">``                ``stiffness=3.0``  [N·m/rad]
``<joint damping="0.2">``              ``damping=0.2``    [N·m·s/rad]
``<joint armature="0.00149376">``      ``armature=0.00149376`` [kg·m²]
``<joint frictionloss="0.02">``        ``friction=0.02``  [N·m]
``actuatorfrcrange="-0.2196 0.2196"``  ``joint_effort_limit=0.2196`` [N·m]
=====================================  ======================================

MuJoCo's position actuator has no velocity gain; the joint's *passive* damping
does that job. A PD drive with target velocity 0 produces the same torque
``kp*(q_target - q) - kd*qdot``, so passive damping maps onto the drive's damping.
"""

import json

import mujoco as mj


from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from . import LEAP_XELA_ISAACLAB_ASSETS_DIR, LEAP_XELA_MUJOCO_ASSET_DIR

LEAP_XELA_USD_PATH = LEAP_XELA_ISAACLAB_ASSETS_DIR / "leap_xela" / "leapXELA.usda"
"""Written by scripts/assets/mjcf_to_usd.py."""

JOINT_NAMES: list[str] = [
    "if_mcp", "if_rot", "if_pip", "if_dip",
    "mf_mcp", "mf_rot", "mf_pip", "mf_dip",
    "rf_mcp", "rf_rot", "rf_pip", "rf_dip",
    "th_cmc", "th_axl", "th_mcp", "th_ipl",
] 

HOME_JOINT_POS: dict[str, float] = {
    "if_mcp": 0.8, "if_rot": 0.0, "if_pip": 0.8, "if_dip": 0.8,
    "mf_mcp": 0.8, "mf_rot": 0.0, "mf_pip": 0.8, "mf_dip": 0.8,
    "rf_mcp": 0.8, "rf_rot": 0.0, "rf_pip": 0.8, "rf_dip": 0.8,
    "th_cmc": 0.8, "th_axl": 0.8, "th_mcp": 0.8, "th_ipl": 0.0,
}

PALM_BODY_NAME = "palm"
GRASP_SITE_OFFSET = (0.11, 0.0, 0.03)
"""``grasp_site`` in the palm (root-link) frame [m]."""

FINGERTIP_SITES: dict[str, tuple[str, tuple[float, float, float]]] = {
    "th_tip": ("th_ds", (-0.004, -0.067, 0.0145)),
    "if_tip": ("if_ds", (-0.004, -0.062, 0.015)),
    "mf_tip": ("mf_ds", (-0.004, -0.062, 0.015)),
    "rf_tip": ("rf_ds", (-0.004, -0.062, 0.015)),
}

FINGERTIP_BODY_NAMES = [body for body, _ in FINGERTIP_SITES.values()]

FLOOR_Z_OFFSET = 0.25

MJCF = LEAP_XELA_MUJOCO_ASSET_DIR / "leapXela_generated_mjx_CoACD.xml"

JOINT_AND_ACTUATOR_PROP_PATH = LEAP_XELA_ISAACLAB_ASSETS_DIR / "joint_and_actuator.json"


def get_joint_and_actuator_prop_from_mujoco_model():
    model = mj.MjModel.from_xml_path(str(MJCF))
    j = model.joint("if_mcp")          # any finger joint: they all share the class
    a = model.actuator("if_mcp_act")
    dof = j.dofadr[0]

    # Keyed by the Isaac Lab ImplicitActuatorCfg names, same as joint_and_actuator.json
    MJ = dict(
        stiffness=float(model.actuator_gainprm[a.id, 0]),  # MJCF kp
        damping=float(model.dof_damping[dof]),
        armature=float(model.dof_armature[dof]),
        friction=float(model.dof_frictionloss[dof]),  # MJCF frictionloss
        joint_effort_limit=float(model.jnt_actfrcrange[j.id, 1]),  # MJCF actuatorfrcrange
    )

    return MJ

def get_joint_and_actuator_prop_from_json(path=JOINT_AND_ACTUATOR_PROP_PATH) -> dict[str, float]:
    """Load the joint/actuator properties, keyed by their Isaac Lab names
    (``stiffness``, ``damping``, ``armature``, ``friction``, ``joint_effort_limit``)."""
    with open(path) as f:
        return {k: float(v) for k, v in json.load(f).items()}


def get_joint_and_actuator_prop(mujoco=False):
    if mujoco:
        return get_joint_and_actuator_prop_from_mujoco_model()
    return get_joint_and_actuator_prop_from_json()



# JSON by default: avoids parsing the MJCF every time this module is imported (every env launch).
# Both sources give the same keys, so mujoco=True also works.
JA_PROP = get_joint_and_actuator_prop(mujoco=False)

LEAP_XELA_CFG = ArticulationCfg(
    spawn = sim_utils.UsdFileCfg(
        usd_path = str(LEAP_XELA_USD_PATH),
        activate_contact_sensors = False,
        rigid_props = PhysxRigidBodyCfg(
            disable_gravity = False, # MuJoCo applies gravity to the fingers; keep parity

            # Max speed (m/s) PhysX may use to push overlapping bodies apart.
            # When a fingertip ends up inside the cube (e.g. after a reset or a
            # large step), the solver separates them at up to this velocity.
            #   - Low (~1-10): overlaps resolve gently over several steps, but
            #     bodies can stay interpenetrated for a while.
            #   - High (1000): effectively uncapped; overlaps resolve in one step,
            #     but deep penetrations can launch the object off the hand.
            # 1000 matches Isaac Lab's Allegro/Shadow hand configs. If the cube
            # gets flung at reset, lower this first.
            max_depenetration_velocity=1000.0,
        ),
        articulation_props = [
            # MuJoCo collides fingers with each other (minus <exclude> pairs, which the
            # converter turned into UsdPhysics FilteredPairsAPI). Keep that.
            PhysxArticulationCfg(
                enabled_self_collisions = True,
                # PhysX TGS solver iterations per physics step for this articulation.
                # Position iterations resolve joint constraints and contacts (keeping
                # links attached, fingers out of the cube). More iterations = stiffer,
                # more accurate contacts and less joint drift, at higher compute cost.
                # 8 is Isaac Lab's default for dexterous hands (Allegro/Shadow); raise
                # to 16-32 if grasps look spongy or the cube slowly sinks into fingers.
                solver_position_iteration_count = 8,
                # Velocity iterations correct velocities after the position pass
                # (restitution, friction refinement). With the TGS solver they add
                # little and can inject energy/jitter, so 0 is the usual choice for
                # manipulation; bump to 1-4 only if friction/bouncing looks off.
                solver_velocity_iteration_count = 0,
            ),
            NewtonArticulationCfg( self_collision_enabled=True),
        ],
    ),
    init_state = ArticulationCfg.InitialStateCfg(
        pos = (0, 0, FLOOR_Z_OFFSET),
        rot = (0, 0, 0, 1), # Isaac Lab 3.x quaternions are (x, y, z, w)!
        joint_pos = dict(HOME_JOINT_POS),
        joint_vel={".*": 0.0},
    ),
    # Same public joint order on PhysX and Newton
    joint_ordering = JOINT_NAMES,
    actuators = {
        "fingers": ImplicitActuatorCfg(
            # Regex list selecting which joints this actuator group drives. ".*" matches
            # every joint, so all 16 LEAP joints share the PD gains/limits below (they all
            # use the same Dynamixel motor). To give some joints different gains, split
            # into multiple groups with narrower patterns, e.g. ["th_.*"] for the thumb.
            # Each joint must be matched by exactly one group, or Isaac Lab raises an error.
            joint_names_expr=[".*"],
            stiffness=JA_PROP["stiffness"],
            damping=JA_PROP["damping"],
            armature=JA_PROP["armature"],
            friction=JA_PROP["friction"],
            joint_effort_limit=JA_PROP["joint_effort_limit"],

        )
    },
    # Shrinks the joint position limits (read from the USD) into a "soft" range that only
    # the RL/MDP code uses. The physics engine never sees it; the hard limits still apply.
    #
    # What: for each joint with hard limits [lower, upper] and mid = (lower + upper) / 2,
    #     soft_lower = mid - factor * (upper - lower) / 2
    #     soft_upper = mid + factor * (upper - lower) / 2
    # exposed as `asset.data.soft_joint_pos_limits` (shape: num_envs x num_joints x 2).
    #
    # Why: a safety margin, so policies are pushed away from the joint stops before they
    # hit them (where the joints get stiff, jittery and unlike the real hand) and episodes
    # can terminate before a real limit is reached.
    #
    # How it's used (isaaclab.envs.mdp):
    #   - rewards.joint_pos_limits            -> penalty for going outside the soft range
    #   - terminations.joint_pos_out_of_limit -> ends the episode outside the soft range
    #   - events.reset_joints_by_offset / _by_scale -> reset joint positions get clamped to it
    #   - events.reset_joints_within_limits_range   -> samples reset positions inside it
    #   - (EMA)JointPositionToLimitsAction          -> an action in [-1, 1] maps onto the soft range
    #   - observations.joint_pos_limit_normalized   -> normalizes joint positions by it
    #
    # 1.0 (the default) = soft limits equal the hard limits, so this line is a no-op;
    # it stays here as a visible knob (e.g. 0.9 keeps 10% of the range away from the stops).

    
    # EMA stands for Exponential Moving Average.
    soft_joint_pos_limit_factor=1.0,
)

"""Fixed-base LEAP-XELA hand. Set ``prim_path`` when adding it to a scene."""