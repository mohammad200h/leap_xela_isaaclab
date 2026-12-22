"""Configurations of the syringe task's action terms.

Kept apart from actions.py so that building a config does not import the term itself (and torch and the
simulator with it), as in Isaac Lab's own ``actions_cfg.py``.
"""

from isaaclab.envs.mdp.actions.actions_cfg import EMAJointPositionToLimitsActionCfg
from isaaclab.utils import configclass


@configclass
class DelayedEMAJointPositionToLimitsActionCfg(EMAJointPositionToLimitsActionCfg):
    """Smoothed joint targets that reach the motors 0 to ``max_delay_steps`` control steps late.

    See :class:`DelayedEMAJointPositionToLimitsAction`.
    """

    # {DIR} is the folder of the module that defines this class, so this points at mdp/actions.py.
    class_type: type | str = "{DIR}.actions:DelayedEMAJointPositionToLimitsAction"

    max_delay_steps: int = 1
    """Longest delay, in control steps. Each env draws its delay from 0 to this at every reset."""
