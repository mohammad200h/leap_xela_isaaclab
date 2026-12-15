"""Everything about the syringe task that depends on the shape of the LEAP-XELA hand.

Positions are in the env's frame: the hand's base is above the origin, the fingers point to +x, the thumb is on
the -y side and +z is up.
"""

import math

from isaaclab.assets import ArticulationCfg
from isaaclab.utils import replace
from isaaclab.visualizers import VisualizerCfg

from leap_xela_isaaclab.assets.leap_xela import FLOOR_Z_OFFSET
from leap_xela_isaaclab.assets.syringe import BARREL_RADIUS, SYRINGE_CFG
from leap_xela_isaaclab.tasks.reorient.config.leap_xela.leap_xela_common import LEAP_XELA_ROBOT_CFG

########
# Hand #
########

PALM_TILT = math.radians(17.7)
"""The hand model comes with its palm tilted by this angle [rad]."""

LEVEL_PALM_ROTATION = (0.0, math.sin(-PALM_TILT / 2), 0.0, math.cos(-PALM_TILT / 2))
"""Makes the palm flat, so the syringe doesn't roll off. Quaternion (x, y, z, w)."""

PALM_HEIGHT = FLOOR_Z_OFFSET + 0.020
"""Height of the levelled palm's highest surface [m]."""

START_JOINT_POS = {
    # Fingers nearly straight, so the syringe can drop onto the palm between them and the thumb.
    "(if|mf|rf)_mcp": 0.2,
    "(if|mf|rf)_rot": 0.0,
    "(if|mf|rf)_pip": 0.4,
    "(if|mf|rf)_dip": 0.3,
    # Thumb behind the pulled-out plunger. Found by a search over thumb poses for the one that stays at least
    # 12 mm clear of the syringe over the whole range of random starts.
    "th_cmc": 0.06,
    "th_axl": 0.64,
    "th_mcp": 0.02,
    "th_ipl": 0.56,
}
"""Joint angles at the start of an episode [rad]."""

SYRINGE_HAND_CFG: ArticulationCfg = replace(
    LEAP_XELA_ROBOT_CFG,
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, FLOOR_Z_OFFSET),
        rot=LEVEL_PALM_ROTATION,
        joint_pos=START_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
)
"""The reorient task's hand, with a level palm and an open starting pose."""

###########
# Syringe #
###########

GRIPPED_POINT_FROM_NEEDLE = 0.150
"""Distance from the needle tip to the part of the barrel that lies over 
the middle of the palm [m].

It puts the barrel's open end just past the index finger, so the thumb can get
behind the plunger.
"""


GRIPPED_POINT_AT_REST = (0.120, 0.0, PALM_HEIGHT + BARREL_RADIUS)
"""Where that part of the barrel lies once the syringe rests on the palm [m]."""

SPAWN_DROP_HEIGHT = 0.020
"""How far above its resting place the syringe starts [m]."""

GRIPPED_POINT_AT_START = (
    GRIPPED_POINT_AT_REST[0],
    GRIPPED_POINT_AT_REST[1],
    GRIPPED_POINT_AT_REST[2] + SPAWN_DROP_HEIGHT,
)

EXTENSION_RANGE = (0.030, 0.050)
"""Plunger extensions drawn at reset [m]. The joint allows 0.15, but the thumb cannot reach that far back."""

BARREL_ACROSS_PALM = (math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4))
"""Quarter turn about x: points the barrel's +z (plunger end) to -y, the thumb's side. Quaternion (x, y, z, w)."""

SYRINGE_OBJECT_CFG: ArticulationCfg = replace(
    SYRINGE_CFG,
    prim_path="{ENV_REGEX_NS}/Syringe",
    init_state=replace(
        SYRINGE_CFG.init_state,
        # The housing's origin is the needle tip, which is on the +y side of the gripped point.
        pos=(
            GRIPPED_POINT_AT_START[0],
            GRIPPED_POINT_AT_START[1] + GRIPPED_POINT_FROM_NEEDLE,
            GRIPPED_POINT_AT_START[2],
        ),
        rot=BARREL_ACROSS_PALM,
    ),
)

###########
# Success #
###########

PUSHED_IN_BELOW = 0.005
"""The plunger counts as pushed in below this extension [m]."""

MIN_GRIPPING_FINGERS = 2
"""Grip fingers (out of index, middle, ring) that must press on the housing for the task to count as done."""

VISUALIZER_CFG = VisualizerCfg(eye=(0.45, -0.45, 0.62), lookat=(0.10, 0.0, 0.27), focal_length=35.0)
"""Play-mode camera: from the thumb's side, above the fingertips."""
