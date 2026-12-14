"""The LEAP-XELA MuJoCo model as the system-identification runs see it.

The fit replays real-hand recordings in MuJoCo, so the model has to match two things:

- the real hand's pose in the world: the recordings were taken with the palm level and facing up,
  while the MJCF's palm is pitched 17.7 degrees (fingers pointing slightly down). Gravity on the
  fingers depends on that angle, so :func:`load_level_hand_spec` levels the palm;
- the physics the Isaac Lab training runs with (Newton / MJWarp, the MuJoCo solver): same step,
  integrator, friction cone and solver settings (:func:`match_training_physics`), so values fitted
  here mean the same thing there.
"""

import mujoco
import numpy as np

from leap_xela_isaaclab.assets import LEAP_XELA_MUJOCO_ASSET_DIR

HAND_MJCF = LEAP_XELA_MUJOCO_ASSET_DIR / "leapXela_generated_mjx_CoACD.xml"
"""Same MJCF as ``leap_xela.MJCF``, the source of the USD the training uses."""

PALM_BODY = "palm"

# Joint names in Isaac Lab's order (``leap_xela.JOINT_NAMES``). Repeated here rather than imported
# so the MuJoCo-only sysid code does not pull in Isaac Lab; recordings.py checks every export file
# against this list, so a mismatch cannot go unnoticed.
JOINT_NAMES: tuple[str, ...] = (
    "if_mcp", "if_rot", "if_pip", "if_dip",
    "mf_mcp", "mf_rot", "mf_pip", "mf_dip",
    "rf_mcp", "rf_rot", "rf_pip", "rf_dip",
    "th_cmc", "th_axl", "th_mcp", "th_ipl",
)

FINGERS: tuple[str, ...] = ("if", "mf", "rf", "th")
"""Joint and body names start with one of these finger prefixes (index, middle, ring, thumb)."""

# Joints that share one set of fitted values (damping, armature, friction loss). The three long
# fingers are built from the same parts, so their mcp joints share values, and so on. The thumb's
# joints are all different parts. th_ipl joins th_mcp: its recordings cannot be used (see
# UNRELIABLE_JOINTS), so it borrows the values of its neighbour instead of getting its own.
JOINT_GROUPS: dict[str, tuple[str, ...]] = {
    "mcp": ("if_mcp", "mf_mcp", "rf_mcp"),
    "rot": ("if_rot", "mf_rot", "rf_rot"),
    "pip": ("if_pip", "mf_pip", "rf_pip"),
    "dip": ("if_dip", "mf_dip", "rf_dip"),
    "th_cmc": ("th_cmc",),
    "th_axl": ("th_axl",),
    "th_mcp_ipl": ("th_mcp", "th_ipl"),
}

UNRELIABLE_JOINTS: tuple[str, ...] = ("th_ipl",)
"""Joints whose recorded angle is wrong: the hardware-to-sim zero of th_ipl is off on this hand
(``HELD_BY_DEFAULT`` in the recorder's sysid_run.py). Their error is left out of the fit."""

# Training physics (tasks/reorient/config/leap_xela/leap_xela_common.py, PhysicsCfg.newton_mjwarp,
# and sim.dt in Isaac Lab's reorient base config): sim.dt = 1/120 s split into 2 MJWarp substeps.
TRAINING_PHYSICS_DT = 1.0 / 120.0
TRAINING_NUM_SUBSTEPS = 2


def actuator_name(joint: str) -> str:
    """The MJCF position actuator that drives ``joint``."""
    return f"{joint}_act"


def sensor_name(joint: str) -> str:
    """The MJCF joint-position sensor that reads ``joint``."""
    return f"{joint}_sensor"


def finger_bodies(spec: mujoco.MjSpec, finger: str) -> list[str]:
    """Names of the bodies (links) that belong to ``finger``: every body named ``<finger>_...``."""
    return [body.name for body in spec.bodies if body.name.startswith(f"{finger}_")]


def level_palm_quat(palm_quat: np.ndarray) -> np.ndarray:
    """The palm orientation with its pitch removed: fingers horizontal, palm facing straight up.

    The MJCF palm's finger axis is the palm body's local z axis. In the world it points along
    about (0.95, 0, -0.30), i.e. 17.7 degrees below horizontal. This turns the palm, about the
    horizontal axis across the palm, by exactly that angle, so the finger axis becomes horizontal
    and the heading (which way the fingers point) stays the same.

    Args:
        palm_quat: The MJCF palm quaternion (w, x, y, z), shape (4,).

    Returns:
        The levelled palm quaternion (w, x, y, z), shape (4,).
    """
    # Where the finger axis (local z) points in the world.
    palm_rotation = np.zeros(9)
    mujoco.mju_quat2Mat(palm_rotation, palm_quat)
    finger_axis = palm_rotation.reshape(3, 3)[:, 2]

    # The same direction flattened onto the floor: the pitch is the angle between the two.
    finger_axis_flat = np.array([finger_axis[0], finger_axis[1], 0.0])
    finger_axis_flat /= np.linalg.norm(finger_axis_flat)

    # The rotation that takes finger_axis onto finger_axis_flat: about their cross product, by the
    # angle between them.
    rotation_axis = np.cross(finger_axis, finger_axis_flat)
    rotation_angle = np.arctan2(np.linalg.norm(rotation_axis), np.dot(finger_axis, finger_axis_flat))
    correction = np.zeros(4)
    mujoco.mju_axisAngle2Quat(correction, rotation_axis / np.linalg.norm(rotation_axis), rotation_angle)

    # Apply the correction in the world frame (left-multiply).
    levelled = np.zeros(4)
    mujoco.mju_mulQuat(levelled, correction, palm_quat)
    return levelled


def match_training_physics(spec: mujoco.MjSpec) -> None:
    """Set the simulation options to what Isaac Lab's Newton/MJWarp training uses.

    The MJCF itself steps at 0.01 s with Euler and only 5 solver iterations. Training steps at
    1/240 s (1/120 s split into 2 substeps) with implicitfast and MJWarp's default solver
    iterations. Fitted damping and friction loss depend on these, so they must be the same.
    """
    spec.option.timestep = TRAINING_PHYSICS_DT / TRAINING_NUM_SUBSTEPS
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    spec.option.iterations = 100
    spec.option.ls_iterations = 50


def load_level_hand_spec(keep_visuals: bool = False) -> mujoco.MjSpec:
    """The hand's MjSpec, palm levelled and facing up, with the training physics options.

    Args:
        keep_visuals: keep the visual-only meshes. The fit removes them (they do not change the
            motion and only slow the rollouts); a viewer needs them, because MuJoCo's viewer hides
            the collision geoms by default.
    """
    spec = mujoco.MjSpec.from_file(str(HAND_MJCF))

    palm = spec.body(PALM_BODY)
    palm.quat = level_palm_quat(np.asarray(palm.quat, dtype=np.float64))

    match_training_physics(spec)

    if keep_visuals:
        return spec

    # Delete geoms that never collide (contype = conaffinity = 0): the visual meshes.
    visual_geoms = [geom for geom in spec.geoms if geom.contype == 0 and geom.conaffinity == 0]
    for geom in visual_geoms:
        spec.delete(geom)
    return spec


def palm_tilt_degrees(model: mujoco.MjModel) -> tuple[float, float]:
    """How far the compiled hand's palm is from level and facing up, at the default pose.

    Returns:
        ``(finger_axis_pitch_deg, palm_normal_tilt_deg)``: the finger axis's angle to the horizontal
        plane, and the angle between the palm's outward normal (local -y) and world +z. Both are 0
        for a level, upward-facing palm.
    """
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    palm_rotation = data.body(PALM_BODY).xmat.reshape(3, 3)

    finger_axis = palm_rotation[:, 2]
    finger_axis_pitch = np.degrees(np.arcsin(np.clip(finger_axis[2], -1.0, 1.0)))

    # The palm's inside (where an object rests) faces along the body's local -y axis.
    palm_normal = -palm_rotation[:, 1]
    palm_normal_tilt = np.degrees(np.arccos(np.clip(palm_normal[2], -1.0, 1.0)))
    return float(finger_axis_pitch), float(palm_normal_tilt)
