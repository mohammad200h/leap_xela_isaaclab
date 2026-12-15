"""The syringe: a floating housing with a plunger that slides in and out of it.

Converted by ``scripts/assets/make_syringe_usd.py`` from ``cyringe_model/cyringe.xml``, which holds the collision
shapes, masses and inertia.

Frames and signs, used by every syringe term of the task:

* The housing's origin is the needle tip. Its +z axis runs along the barrel towards the plunger.
* The joint ``squeeze`` is 0 when the plunger is fully in and NEGATIVE when it is pulled out (down to -0.15 m).
  The task talks about "extension" instead, a positive length: ``extension = -joint position``.
"""

from isaaclab_newton.sim.schemas import NewtonArticulationCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from . import LEAP_XELA_ISAACLAB_ASSETS_DIR

SYRINGE_USD_PATH = LEAP_XELA_ISAACLAB_ASSETS_DIR / "syringe" / "cyringe_model.usda"

PLUNGER_JOINT_NAME = "squeeze"
HOUSING_BODY_NAME = "housing"

# Measured from the meshes [m].
BARREL_RADIUS = 0.022
BARREL_START = 0.020  # distance from the needle tip to where the wide part of the barrel begins
FLANGE_END = 0.221  # distance from the needle tip to the open end of the barrel
PAD_WHEN_PUSHED_IN = 0.2315  # distance from the needle tip to the plunger's thumb pad at extension 0

PLUNGER_FRICTION = 0.1
"""Friction of the plunger in the barrel [N]. The value in cyringe.xml, far easier than a real syringe.

Do not raise it to make the plunger harder to push. MuJoCo's joint friction is a soft constraint, and the plunger is
very light, so it creeps under any force: with 4 N of friction, a push of 2 N still moved it 47 mm in half a second
(measured 2026-12-14). Use ``PLUNGER_DAMPING`` instead, which follows speed = force / damping closely.
"""

PLUNGER_DAMPING = 0.5
"""Resistance that grows with the plunger's speed [N·s/m], like liquid squeezed through a needle. 0 = empty syringe."""

PLUNGER_DAMPING_RANGE = (0.0, 10.0)
"""Lower and upper limit of the plunger damping [N·s/m] under ``presets=randomized``, drawn anew every episode.

Without the preset every episode uses ``PLUNGER_DAMPING``. At 50, a 2.5 N thumb push moves the plunger 5 cm/s, so
the stroke takes about 1 s of the 6 s episode. A policy trained without resistance still succeeded 93% of the time
at 100 (measured 2026-12-14), so this range should stay learnable.
"""

PLUNGER_ARMATURE = 0.005
"""Extra inertia along the plunger's slide [kg], also from cyringe.xml. It keeps the light plunger stable."""

SYRINGE_CFG = ArticulationCfg(
    spawn = sim_utils.UsdFileCfg(
        usd_path = str(SYRINGE_USD_PATH),
        activate_contact_sensors = False,
        # The shaft's cylinders sit inside the barrel's solid cylinder.
        # If the two could collide, the physics would
        # fire the plunger out of the barrel.
        articulation_props = NewtonArticulationCfg(self_collision_enabled = False)

    ),
    init_state = ArticulationCfg.InitialStateCfg(
        joint_pos = {PLUNGER_JOINT_NAME: 0.0} 
    ),
    actuators = {
        # Nothing drives the plunger: stiffness 0 means no motor pulls it to a target.
        # The entry is still needed,
        # because it is how Isaac Lab sets the joint's resistance.
        "plunger": ImplicitActuatorCfg(
            joint_names_expr=[PLUNGER_JOINT_NAME],
            stiffness=0.0,
            damping=PLUNGER_DAMPING,
            friction=PLUNGER_FRICTION,
            armature=PLUNGER_ARMATURE,
        )
    }
)
"""Free-floating syringe. Set ``prim_path`` and the spawn pose when adding it to a scene."""
