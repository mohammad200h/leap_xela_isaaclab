
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.markers import VisualizationMarkersCfg

from . import LEAP_XELA_ISAACLAB_ASSETS_DIR
from .leap_xela import FLOOR_Z_OFFSET

CUBE_USD_PATH = LEAP_XELA_ISAACLAB_ASSETS_DIR / "cube" / "cube.usda"
GOAL_CUBE_USD_PATH = LEAP_XELA_ISAACLAB_ASSETS_DIR / "cube" / "goal_cube.usda"

CUBE_HALF_SIZE = 0.0385
CUBE_SPAWN_POS = (0.1, 0.0, 0.05 + FLOOR_Z_OFFSET)
GOAL_DISPLAY_POS = (0.325, 0.17, 0.0475 + FLOOR_Z_OFFSET)


# Cube 

CUBE_CFG = RigidObjectCfg(
    spawn = sim_utils.UsdFileCfg(
        usd_path = str(CUBE_USD_PATH),
        rigid_props=[
            sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=False),
            PhysxRigidBodyCfg(
                disable_gravity = False,
                # Gyroscopic forces: adds the torque -w x (I*w) from Euler's rotation
                # equations (what makes a spinning top precess). PhysX drops this term
                # by default for cost/stability; this flag puts it back.
                # For a cube it is ~a no-op: inertia is isotropic (I = k*identity), so
                # I*w is parallel to w and the cross product is zero.
                # Kept for parity with Isaac Lab's Allegro/Shadow in-hand cube configs.
                enable_gyroscopic_forces = True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                max_depenetration_velocity=1000.0,
            )
        ]
    ),
    init_state = RigidObjectCfg.InitialStateCfg(pos=CUBE_SPAWN_POS, rot=(0, 0, 0, 1.0))
)

# Visual Cube representing the Goal
GOAL_MARKER_CFG = VisualizationMarkersCfg(
    prim_path="/Visuals/goal_cube",
    markers={"goal": sim_utils.UsdFileCfg(usd_path=str(GOAL_CUBE_USD_PATH))},
)

