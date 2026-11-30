"""Configuration of the XELA fingertip tactile sensor (Lesson 12)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.sensors import SensorBaseCfg
from isaaclab.utils import configclass

from .taxels import TAXEL_MAP_PATH

if TYPE_CHECKING:
    from .xela_tactile import XelaTactile


@configclass
class XelaTactileCfg(SensorBaseCfg):
    """Configuration for :class:`XelaTactile`.

    :attr:`prim_path` is the robot root, for example ``{ENV_REGEX_NS}/Robot``. The fingertip bodies named in
    the taxel map are found under it.
    """

    class_type: type[XelaTactile] | str = "{DIR}.xela_tactile:XelaTactile"

    taxel_map_path: str = str(TAXEL_MAP_PATH)
    """JSON written by ``scripts/assets/make_taxel_map.py``: fingertip bodies, taxel centres and normals."""

    spread_sigma: float = 0.0015
    """Standard deviation of the Gaussian that spreads a contact's force over nearby taxels [m].

    Same default as ROBOTIS' HX5-D20 sensor (1.5 mm). With the 5 mm spacing along the centre line, a contact
    on a taxel keeps about 99 % there, and one halfway between two taxels splits 50/50. 0 gives everything
    to the nearest taxel.
    """

    max_distance: float = 0.010
    """A contact farther than this from every taxel is not on the skin, for example on the fingernail [m].

    The model's 24 sites form a cross (a centre line and two arcs), not a full grid, so each taxel stands
    for the patch of skin nearest to it. Measured on Newton with random actions (Lesson 12): 3 mm keeps
    only 31 % of the fingertips' pressing force, 10 mm keeps 87 %, and what 10 mm drops is mostly the
    fingertip's back and the finger base behind the skin.
    """

    min_normal_alignment: float = 0.5
    """Smallest cosine between the contact normal and the nearest taxel's normal (0.5 = 60 degrees).

    The distance check already leaves out most contacts that are not on the skin. This one drops a contact
    on the skin's rim that pushes from the side.
    """
