"""Camera-based (GelSight-like) tactile pads on the 18 XELA patches of LEAP-XELA (Lesson 24).

Each pad reports a deformation map, how far the touched object pushed the gel in at every pixel, the way
TactileSim (https://tactilesim.github.io/) models the Sharpa fingertip.
"""

from .deformation import GelPadDeformation
from .geometry import (
    CappedCylinder,
    depth_inside_capped_cylinder,
    distance_outside_capped_cylinder,
    read_collision_cylinders,
)
from .pad_map import GEL_PAD_MAP_PATH, GelPad, load_gel_pads
