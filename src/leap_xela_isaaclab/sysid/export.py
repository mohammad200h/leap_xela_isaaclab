"""Turn a fitted ``mujoco.sysid.ParameterDict`` into physical values for Isaac Lab's actuator config.

The fit works in multipliers of the MJCF values (see parameters.py); this module multiplies them
back out, per joint, in the units ``ImplicitActuatorCfg`` takes:

=================  ==========================  =========================
MJCF               Isaac Lab ImplicitActuator   unit
=================  ==========================  =========================
joint damping      ``damping``                  N m s/rad
joint armature     ``armature``                 kg m^2
joint frictionloss ``friction``                 N m
position kp        ``stiffness``                N m/rad (not fitted)
=================  ==========================  =========================
"""

import json
from pathlib import Path

import mujoco
import numpy as np
from mujoco import sysid

from leap_xela_isaaclab.sysid.hand_model import FINGERS, JOINT_GROUPS, JOINT_NAMES
from leap_xela_isaaclab.sysid.parameters import DELAY_PARAMETER, JOINT_ATTRIBUTES, KP_PARAMETER, NominalHand

# Isaac Lab's name for each fitted joint quantity (parameters.JOINT_ATTRIBUTES prefix -> cfg field).
ISAAC_FIELD: dict[str, str] = {"damping": "damping", "armature": "armature", "friction_loss": "friction"}


def group_of_joint() -> dict[str, str]:
    """joint name -> the JOINT_GROUPS group it belongs to."""
    return {joint: group for group, joints in JOINT_GROUPS.items() for joint in joints}


def physical_values_per_joint(parameters: sysid.ParameterDict, nominal: NominalHand) -> dict[str, dict[str, float]]:
    """Isaac Lab actuator values for each joint: ``{joint: {"damping": .., "armature": .., "friction": ..,
    "stiffness": ..}}``, each the MJCF value times its group's fitted multiplier."""
    groups = group_of_joint()
    values = {}
    for joint in JOINT_NAMES:
        joint_values = {}
        for prefix, attribute in JOINT_ATTRIBUTES.items():
            multiplier = float(parameters[f"{prefix}_x_{groups[joint]}"].value[0])
            joint_values[ISAAC_FIELD[prefix]] = nominal.joint_values[attribute][joint] * multiplier
        joint_values["stiffness"] = float(parameters[KP_PARAMETER].value[0])
        values[joint] = joint_values
    return values


def confidence_half_widths(
    parameters: sysid.ParameterDict, residuals: list[np.ndarray], jacobian: np.ndarray
) -> dict[str, float]:
    """95 % confidence half-width of each fitted parameter, from the slopes at the optimum.

    These assume the leftover error is independent noise. It is not (neighbouring 60 Hz samples
    err together), so read them as a ranking of how well the data pins each parameter, not as true
    error bars: a half-width as large as the value means the data hardly constrains it.
    """
    _, half_widths = sysid.calculate_intervals(residuals, jacobian)
    names = parameters.get_non_frozen_parameter_names()
    return {name: float(width) for name, width in zip(names, np.ravel(half_widths), strict=True)}


def write_identified_actuator(
    path: Path,
    parameters: sysid.ParameterDict,
    nominal: NominalHand,
    half_widths: dict[str, float],
    rms: dict[str, dict[str, dict[str, float]]],
    notes: dict[str, str],
) -> None:
    """Write the result as JSON.

    Args:
        path: output file.
        parameters: the fitted parameters.
        nominal: the MJCF values the multipliers act on.
        half_widths: ``confidence_half_widths`` of the fitted parameters.
        rms: ``{split: {"mjcf" | "fitted": {joint: rms_rad}}}``.
        notes: free-text provenance (data directory, physics settings, ...).
    """
    multipliers = {
        name: {"value": float(parameters[name].value[0]), "confidence_95_half_width": half_widths.get(name)}
        for name in parameters.get_non_frozen_parameter_names()
    }
    result = {
        "notes": notes,
        "mujoco_version": mujoco.__version__,
        "isaac_lab_actuator_per_joint": physical_values_per_joint(parameters, nominal),
        "link_mass_multiplier": {finger: float(parameters[f"mass_x_{finger}"].value[0]) for finger in FINGERS},
        "delay_s": float(parameters[DELAY_PARAMETER].value[0]),
        "fitted_parameters": multipliers,
        "rms_error_rad": rms,
    }
    path.write_text(json.dumps(result, indent=2))
