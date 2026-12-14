"""The physical parameters the fit adjusts, as a ``mujoco.sysid.ParameterDict``.

Every fitted value is a dimensionless *multiplier* on the value the MJCF has today, not the
physical value itself. Reason: ``mujoco.sysid`` estimates slopes by finite differences with a step of
about 1e-8 x max(1, |value|). On a raw armature of 1.5e-3 kg m^2 that step is a 1e-5 relative change,
lost in the contact solver's noise. On a multiplier near 1 it is a well-sized step. ``export.py``
turns multipliers back into physical values.

Fitted (26 numbers):

- per joint group (``hand_model.JOINT_GROUPS``, 7 groups): joint damping, armature, friction loss;
- per finger (4): a mass multiplier on all its links (inertia scaled with it, centre of mass kept);
- one delay, in seconds, between the hand's motion and its readings (``mujoco.sysid`` shifts the
  simulated joint angles; for a position-controlled hand this matches a command delay).

Not fitted: the position gain kp (frozen at the MJCF's 3.0 N m/rad). With only palm-up recordings a
finger's sag under gravity is about mass x g x lever / kp, so mass and kp only show up as a ratio;
kp is held and the mass multiplier absorbs that ratio. It is listed as a frozen parameter so the
report shows it.
"""

import dataclasses
from collections.abc import Callable

import mujoco
import numpy as np
from mujoco import sysid

from leap_xela_isaaclab.sysid.hand_model import FINGERS, JOINT_GROUPS, actuator_name, finger_bodies

# Multiplier bounds on the MJCF value, wide enough to span what a small Dynamixel-driven finger
# joint can plausibly have (nominal: damping 0.2 N m s/rad, armature 1.5e-3 kg m^2, friction loss
# 0.02 N m):
#   damping   x0.05 .. x7.5  ->  0.01 .. 1.5 N m s/rad
#   armature  x0.067 .. x13  ->  1e-4 .. 2e-2 kg m^2
#   friction  x0 .. x10      ->  0 .. 0.2 N m
# Mass is a CAD estimate; x0.5 .. x2 covers both CAD errors and the kp ratio it absorbs (see above).
DAMPING_MULTIPLIER_BOUNDS = (0.05, 7.5)
ARMATURE_MULTIPLIER_BOUNDS = (0.067, 13.4)
FRICTION_LOSS_MULTIPLIER_BOUNDS = (0.0, 10.0)
MASS_MULTIPLIER_BOUNDS = (0.5, 2.0)
DELAY_BOUNDS_S = (0.0, 0.1)
NOMINAL_DELAY_S = 0.05
"""The recorder's cross-correlation estimate for every joint (``estimated_delay_ms`` in index.json)."""

DELAY_PARAMETER = "delay_s"
KP_PARAMETER = "kp"

# Joint attributes the multipliers act on, by parameter prefix.
JOINT_ATTRIBUTES: dict[str, str] = {
    "damping": "damping",
    "armature": "armature",
    "friction_loss": "frictionloss",
}
MULTIPLIER_BOUNDS: dict[str, tuple[float, float]] = {
    "damping": DAMPING_MULTIPLIER_BOUNDS,
    "armature": ARMATURE_MULTIPLIER_BOUNDS,
    "friction_loss": FRICTION_LOSS_MULTIPLIER_BOUNDS,
}


@dataclasses.dataclass(frozen=True)
class NominalHand:
    """The MJCF's own values, read once before any fitting changes the spec.

    The fit compiles the same MjSpec again and again, writing each candidate into it. A modifier
    therefore always sets ``nominal x multiplier``; it must never multiply what is already in the
    spec, or the changes would pile up across candidates.
    """

    joint_values: dict[str, dict[str, float]]
    """attribute ("damping", "armature", "frictionloss") -> joint name -> MJCF value."""
    body_mass: dict[str, float]
    """body name -> mass, kg."""
    body_inertia: dict[str, np.ndarray]
    """body name -> diagonal inertia (3,), kg m^2, about the body's principal axes."""
    kp: float
    """Position gain shared by all actuators, N m/rad."""


def get_joint_attribute(joint: mujoco.MjsJoint, attribute: str) -> float:
    """A joint's damping / armature / friction loss as one number.

    In MuJoCo 3.12, ``damping`` is an array of 3 polynomial coefficients (torque = -(c0 qdot + c1
    qdot^2 + ...)); only the linear coefficient c0 is used by this MJCF and by Isaac Lab.
    """
    return float(np.atleast_1d(getattr(joint, attribute))[0])


def put_joint_attribute(joint: mujoco.MjsJoint, attribute: str, value: float) -> None:
    """Write ``value`` as the joint's damping / armature / friction loss (the linear coefficient of
    damping, the higher ones left at their MJCF value of 0)."""
    current = getattr(joint, attribute)
    if np.ndim(current) == 0:
        setattr(joint, attribute, value)
    else:
        coefficients = np.array(current, dtype=np.float64)
        coefficients[0] = value
        setattr(joint, attribute, coefficients)


def read_nominal_hand(spec: mujoco.MjSpec) -> NominalHand:
    """Read the values the multipliers act on, before the spec is modified."""
    joint_values = {
        attribute: {joint.name: get_joint_attribute(joint, attribute) for joint in spec.joints}
        for attribute in JOINT_ATTRIBUTES.values()
    }

    # Every finger link; the palm is fixed to the world, so its mass does not matter.
    finger_links = [body for finger in FINGERS for body in finger_bodies(spec, finger)]
    body_mass = {name: float(spec.body(name).mass) for name in finger_links}
    body_inertia = {name: np.array(spec.body(name).inertia, dtype=np.float64) for name in finger_links}

    # A position actuator stores kp as gainprm[0] (and -kp as biasprm[1]).
    kp = float(spec.actuator(actuator_name("if_mcp")).gainprm[0])
    return NominalHand(joint_values, body_mass, body_inertia, kp)


def set_joint_attribute(nominal: NominalHand, attribute: str, joints: tuple[str, ...]) -> Callable:
    """A modifier writing ``nominal value x multiplier`` into ``attribute`` of each of ``joints``."""

    def modifier(spec: mujoco.MjSpec, parameter: sysid.Parameter) -> None:
        multiplier = parameter.value[0]
        for joint in joints:
            put_joint_attribute(spec.joint(joint), attribute, nominal.joint_values[attribute][joint] * multiplier)

    return modifier


def set_finger_mass(nominal: NominalHand, finger: str) -> Callable:
    """A modifier scaling the mass and inertia of every link of ``finger`` by the multiplier.

    Scaling mass and inertia together is what a denser (or lighter) link of the same shape does;
    the centre of mass stays where CAD put it.
    """

    def modifier(spec: mujoco.MjSpec, parameter: sysid.Parameter) -> None:
        multiplier = parameter.value[0]
        for body in finger_bodies(spec, finger):
            spec.body(body).mass = nominal.body_mass[body] * multiplier
            spec.body(body).inertia = nominal.body_inertia[body] * multiplier

    return modifier


def build_parameters(nominal: NominalHand) -> sysid.ParameterDict:
    """All fitted parameters (multipliers start at 1, i.e. at the MJCF values) plus frozen kp."""
    parameters = sysid.ParameterDict()

    # Joint damping, armature and friction loss for each joint group.
    for prefix, attribute in JOINT_ATTRIBUTES.items():
        lower, upper = MULTIPLIER_BOUNDS[prefix]
        for group, joints in JOINT_GROUPS.items():
            parameters.add(sysid.Parameter(
                f"{prefix}_x_{group}", nominal=1.0, min_value=lower, max_value=upper,
                modifier=set_joint_attribute(nominal, attribute, joints),
            ))

    # Mass multiplier for each finger.
    for finger in FINGERS:
        parameters.add(sysid.Parameter(
            f"mass_x_{finger}", nominal=1.0,
            min_value=MASS_MULTIPLIER_BOUNDS[0], max_value=MASS_MULTIPLIER_BOUNDS[1],
            modifier=set_finger_mass(nominal, finger),
        ))

    # Delay: no modifier; the SignalTransform built in fit.py reads it when comparing signals.
    parameters.add(sysid.Parameter(
        DELAY_PARAMETER, nominal=NOMINAL_DELAY_S, min_value=DELAY_BOUNDS_S[0], max_value=DELAY_BOUNDS_S[1],
    ))

    # kp is held fixed (see the module docstring). Frozen parameters are not optimized and their
    # modifier is not called, so it needs none.
    parameters.add(sysid.Parameter(KP_PARAMETER, nominal=nominal.kp, min_value=nominal.kp,
                                   max_value=nominal.kp, frozen=True))
    return parameters
