"""Syringe task for the LEAP-XELA hand: grip the housing with three fingers, 
push the plunger with the thumb.

Unlike the reorient task, which inherits its MDP from Isaac Lab's core task,
every part is written out here.

By default the task trains under domain randomization (see the "Domain randomization" section below): the
syringe's friction and mass, the plunger's resistance, the hand's motors and links, a slightly tilted palm, a
delay on the motor commands and noise on the joint readings. ``presets=fixed`` turns all of it off, so that every
episode has the same physics. (``presets=randomized`` also exists and names the default explicitly.)
"""

import math

from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import DomeLightCfg, GroundPlaneCfg, SimulationCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils import clone, configclass
from isaaclab.utils.noise import UniformNoiseCfg
from isaaclab_tasks.utils import PresetCfg

from leap_xela_isaaclab.assets.leap_xela import JOINT_NAMES
from leap_xela_isaaclab.assets.syringe import PLUNGER_DAMPING_RANGE, PLUNGER_JOINT_NAME
from leap_xela_isaaclab.tasks.reorient.config.leap_xela.leap_xela_common import PhysicsCfg

from ... import mdp
from . import syringe_common as common

#########
# Scene #
#########

@configclass
class SyringeSceneCfg(InteractiveSceneCfg):
    """Ground, light, the hand with its palm level, and the syringe above it."""

    num_envs = 8192
    env_spacing = 0.75

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/Light", 
                         spawn=DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    )

    robot: ArticulationCfg = common.SYRINGE_HAND_CFG
    syringe: ArticulationCfg = common.SYRINGE_OBJECT_CFG

    # Contact forces between the links of the three grip fingers and the housing. The filter matters: without it
    # the sensor would also report fingers touching each other, the palm or the plunger.
    finger_contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*/(if|mf|rf)_(px|md|ds)",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Syringe/Geometry/housing"],
    )

########################
# Domain randomization #
########################
# On by default; ``presets=fixed`` turns it off. Each randomized value is drawn anew for each env at every reset, so the
# policy meets a different hand and syringe in every episode. The ranges are guesses that bracket the simulated
# values; none of them was measured on the real hand or syringe.

SYRINGE_FRICTION_RANGE = (0.5, 1.2)
"""Friction coefficient of the syringe's surfaces (housing and plunger). The simulated syringe has 1.0.

The low end is plastic on the fingers' rubber skin at its most slippery; the reorient task could not learn at
the hand's own 0.2 to 0.5, so lower values would likely make the task unlearnable rather than robust.
"""

HAND_FRICTION_UNDER_RANDOMIZATION = SYRINGE_FRICTION_RANGE[0]
"""Friction coefficient of the hand's surfaces under domain randomization (``presets=fixed`` keeps 1.0).

MJWarp gives a contact the LARGER of the two touching surfaces' friction (the max in mujoco_warp's
collision_core.py). With the hand at 1.0, every hand-syringe contact would be 1.0 whatever the syringe drew.
With the hand at the bottom of SYRINGE_FRICTION_RANGE, every contact gets the syringe's draw.
"""

SYRINGE_MASS_SCALE_RANGE = (0.7, 1.5)
"""Multiplier on the masses of the housing (40 g) and the plunger (30 g). The top end is roughly a syringe
partly filled with water. The inertias are scaled by the same factor."""

HAND_LINK_MASS_SCALE_RANGE = (0.6, 1.8)
"""Multiplier on the mass and inertia of each hand link, drawn per link (the palm too, which is fixed in place
and so unaffected).

The system identification of 2026-12-09 fitted per-finger mass multipliers from 0.58 (index) to 1.82 (ring),
so the real fingers may move quite differently from the simulated ones under the same commands. (The hand's
gravity is off, so these masses change only how the fingers accelerate, not how they sag.)
"""

HAND_STIFFNESS_SCALE_RANGE = (0.8, 1.2)
"""Multiplier on each finger joint's position gain (kp = 3.0 N·m/rad)."""

HAND_DAMPING_SCALE_RANGE = (0.7, 1.3)
"""Multiplier on each finger joint's drive damping (kd = 0.2 N·m·s/rad).

It does not touch the second 0.2 that Newton reads from the USD as passive damping (the "double damping" found
in the system identification), so the total damping varies from 0.34 to 0.46 rather than by a factor.
"""

HAND_JOINT_FRICTION_SCALE_RANGE = (0.5, 2.0)
"""Multiplier on each finger joint's dry friction (0.02 N·m)."""

HAND_ARMATURE_SCALE_RANGE = (0.7, 1.3)
"""Multiplier on each finger joint's armature (motor rotor inertia, 0.0015 kg·m²)."""

MAX_PALM_TILT = math.radians(1.5)
"""Largest tilt of the palm away from level, about each horizontal axis [rad].

Simulated by tilting gravity instead of the hand (the hand's own gravity is off, so only the syringe feels it).
A small tilt matters: the syringe is a cylinder lying on the palm, and on a 1.5° slope it rolls at about
0.17 m/s², about 4 cm in the 0.7 s the fingers take to close.
"""

STANDARD_GRAVITY = 9.81
"""[m/s²]"""

PALM_TILT_GRAVITY = STANDARD_GRAVITY * math.sin(MAX_PALM_TILT)
"""Largest sideways component of gravity that MAX_PALM_TILT gives [m/s²]."""

MAX_ACTION_DELAY_STEPS = 1
"""Longest delay between the policy's decision and the motors acting on it, in control steps (1 step = 33 ms).

Each env draws 0 or 1 step at every reset. One step is a guess at the USB and Dynamixel bus time on the real
hand at 30 Hz.
"""

JOINT_POSITION_NOISE = 0.01
"""Largest error added to each joint position reading, in the observation's units, where -1 to +1 spans the
joint's range: 0.01 is half a percent of the range, 0.6° on a joint that turns through 120°. Dynamixel encoders
are finer than that; the error stands for calibration offsets."""

JOINT_VELOCITY_NOISE = 0.1
"""Largest error added to each joint velocity reading [rad/s], before the observation's 0.2 scale."""

#######
# MDP #
#######

@configclass
class ActionsCfg:
    """Position targets for the 16 finger joints: -1 is a joint's lower limit, +1 its upper limit."""

    joint_pos = mdp.EMAJointPositionToLimitsActionCfg(
        asset_name="robot", joint_names=JOINT_NAMES, alpha=0.3, rescale_to_limits=True
    )


@configclass
class DelayedActionsCfg:
    """The same targets, reaching the motors 0 to MAX_ACTION_DELAY_STEPS control steps late."""

    joint_pos = mdp.DelayedEMAJointPositionToLimitsActionCfg(
        asset_name="robot",
        joint_names=JOINT_NAMES,
        alpha=0.3,
        rescale_to_limits=True,
        max_delay_steps=MAX_ACTION_DELAY_STEPS,
    )


@configclass
class SyringeActionPresetCfg(PresetCfg):
    """By default the motor commands are delayed; ``presets=fixed`` sends them at once."""

    randomized = DelayedActionsCfg()
    fixed = ActionsCfg()
    default = randomized


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """What the policy sees: the hand, the syringe, and how the two relate."""

        joint_pos = ObsTerm(func=mdp.joint_pos_limit_normalized, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_vel = ObsTerm(func=mdp.joint_vel, scale=0.2, params={"asset_cfg": SceneEntityCfg("robot")})
        fingertip_positions = ObsTerm(func=mdp.fingertip_positions)
        syringe_pose = ObsTerm(func=mdp.syringe_pose)
        syringe_lin_vel = ObsTerm(func=mdp.root_lin_vel_w, params={"asset_cfg": SceneEntityCfg("syringe")})
        syringe_ang_vel = ObsTerm(func=mdp.root_ang_vel_w, scale=0.2, params={"asset_cfg": SceneEntityCfg("syringe")})
        plunger_extension = ObsTerm(func=mdp.plunger_extension)
        plunger_velocity = ObsTerm(func=mdp.plunger_velocity)
        thumb_to_pad = ObsTerm(func=mdp.thumb_to_pad)
        fingers_pressing = ObsTerm(func=mdp.fingers_pressing)
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class NoisyPolicyObservationsCfg(ObservationsCfg.PolicyCfg):
    """The same observations, with uniform noise on the joint readings.

    Only the joints get noise: they are the only readings the real hand has. The syringe's state is privileged
    information that a later student policy will have to estimate itself.
    """

    def __post_init__(self):
        super().__post_init__()
        # Without this the observation manager skips every noise term.
        self.enable_corruption = True
        self.joint_pos.noise = UniformNoiseCfg(n_min=-JOINT_POSITION_NOISE, n_max=JOINT_POSITION_NOISE)
        self.joint_vel.noise = UniformNoiseCfg(n_min=-JOINT_VELOCITY_NOISE, n_max=JOINT_VELOCITY_NOISE)


@configclass
class NoisyObservationsCfg(ObservationsCfg):
    policy: NoisyPolicyObservationsCfg = NoisyPolicyObservationsCfg()


@configclass
class SyringeObservationPresetCfg(PresetCfg):
    """By default the joint readings are noisy; ``presets=fixed`` gives them exactly."""

    randomized = NoisyObservationsCfg()
    fixed = ObservationsCfg()
    default = randomized


@configclass
class EventCfg:
    """Fixed friction at startup, and the random start of every episode."""

    # The hand's USD carries low friction (0.2 to 0.5) from the MJCF. The reorient task found that too slippery
    # to learn with and uses 1.0; the syringe's USD already has 1.0.
    hand_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (1.0, 1.0),
            "dynamic_friction_range": (1.0, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 1,
        },
    )
    reset_hand = EventTerm(
        func=mdp.reset_reorient_hand,
        mode="reset",
        # The position noise is a fraction of each joint's range, not radians. Larger values put the thumb
        # inside the syringe.
        params={"joint_position_noise": 0.03, "joint_velocity_noise": 0.0},
    )
    reset_syringe = EventTerm(
        func=mdp.reset_syringe_above_palm,
        mode="reset",
        params={
            "gripped_point": common.GRIPPED_POINT_AT_START,
            "distance_from_needle": common.GRIPPED_POINT_FROM_NEEDLE,
            "position_noise": 0.01,
            "max_heading": 0.1,
            "max_roll": 0.3,
            "extension_range": common.EXTENSION_RANGE,
        },
    )


@configclass
class RandomizedEventCfg(EventCfg):
    """The events above, plus new physics for the syringe, the hand and the palm's tilt every episode.

    The ranges and why they were chosen are in the "Domain randomization" section at the top of this file.
    All terms run at reset, so each episode gets new values. Newton writes them on the GPU, so this costs no
    copies to the CPU (PhysX would recommend "startup" for some of them).
    """

    def __post_init__(self):
        super().__post_init__()
        # The hand at the bottom of the syringe's friction range, so that the syringe's draw decides each
        # contact: see HAND_FRICTION_UNDER_RANDOMIZATION.
        self.hand_friction.params["static_friction_range"] = (
            HAND_FRICTION_UNDER_RANDOMIZATION,
            HAND_FRICTION_UNDER_RANDOMIZATION,
        )
        self.hand_friction.params["dynamic_friction_range"] = (
            HAND_FRICTION_UNDER_RANDOMIZATION,
            HAND_FRICTION_UNDER_RANDOMIZATION,
        )

    # Syringe.
    syringe_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("syringe", body_names=".*"),
            "static_friction_range": SYRINGE_FRICTION_RANGE,
            # Newton has a single friction coefficient and ignores this, but the term requires it.
            "dynamic_friction_range": SYRINGE_FRICTION_RANGE,
            "restitution_range": (0.0, 0.0),
            "num_buckets": 1,
        },
    )
    syringe_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("syringe", body_names=".*"),
            "mass_distribution_params": SYRINGE_MASS_SCALE_RANGE,
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    plunger_damping = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("syringe", joint_names=[PLUNGER_JOINT_NAME]),
            # "abs": the drawn number IS the damping, not a multiplier of PLUNGER_DAMPING. A multiplier
            # could never move a damping of 0 away from 0.
            "damping_distribution_params": PLUNGER_DAMPING_RANGE,
            "operation": "abs",
            "distribution": "uniform",
        },
    )

    # Hand.
    hand_link_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": HAND_LINK_MASS_SCALE_RANGE,
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    hand_motor_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": HAND_STIFFNESS_SCALE_RANGE,
            "damping_distribution_params": HAND_DAMPING_SCALE_RANGE,
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    # Not Isaac Lab's randomize_joint_parameters for the friction: it would also scale the joints' passive
    # damping (see randomize_joint_dry_friction).
    hand_joint_friction = EventTerm(
        func=mdp.randomize_joint_dry_friction,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "scale_range": HAND_JOINT_FRICTION_SCALE_RANGE,
        },
    )
    hand_joint_armature = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "armature_distribution_params": HAND_ARMATURE_SCALE_RANGE,
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    # Palm tilt, as gravity tilted the other way.
    palm_tilt = EventTerm(
        func=mdp.randomize_physics_scene_gravity,
        mode="reset",
        params={
            # "abs": the drawn vector IS the gravity. "add" would pile each episode's tilt onto the last one's.
            "gravity_distribution_params": (
                [-PALM_TILT_GRAVITY, -PALM_TILT_GRAVITY, -STANDARD_GRAVITY],
                [PALM_TILT_GRAVITY, PALM_TILT_GRAVITY, -STANDARD_GRAVITY],
            ),
            "operation": "abs",
            "distribution": "uniform",
        },
    )


@configclass
class SyringeEventPresetCfg(PresetCfg):
    """By default new physics is drawn at every reset (see RandomizedEventCfg).

    ``presets=fixed`` keeps everything fixed, the plunger damping at PLUNGER_DAMPING (assets/syringe.py).
    """

    randomized = RandomizedEventCfg()
    fixed = EventCfg()
    default = randomized


@configclass
class RewardsCfg:
    """A path to the goal: fingers curl, fingers grip, thumb finds the pad,
       plunger goes in, hold it."""

    fingertips_near_barrel = RewTerm(
        func=mdp.fingertips_near_barrel, 
        weight=0.5, 
        params={"length_scale": 0.05}
    )
    grip = RewTerm(func=mdp.grip, weight=1.0)
    thumb_near_pad = RewTerm(
        func=mdp.thumb_near_pad, 
        weight=1.0, 
        params={"length_scale": 0.05}
    )
    pushed_while_gripping = RewTerm(
        func=mdp.pushed_while_gripping,
        weight=4.0, 
        params={"full_extension": common.EXTENSION_RANGE[1]}
    )
    success = RewTerm(
        func=mdp.success,
        weight=5.0,
        params={"pushed_in_below": common.PUSHED_IN_BELOW,
                "min_fingers": common.MIN_GRIPPING_FINGERS
        },
    )
    barrel_moved = RewTerm(
        func=mdp.barrel_moved,
        weight=-10.0,
        params={
            "distance_from_needle": common.GRIPPED_POINT_FROM_NEEDLE,
            "rest_position": common.GRIPPED_POINT_AT_REST,
        },
    )
    # Without this the policy pushes the plunger in before the fingers close, and the thumb shoves the whole
    # syringe along the palm at about 45 mm/s for 0.5 s. Gripping first delays success by about 15 steps
    # (15 x 5 = 75), so the slide must cost more than that: at weight -150 it costs 150 x 0.045 = 6.75 per
    # step, about 100 over the 15 steps.
    # barrel_moved alone is far too weak for this: a 16 mm slide costs it only 0.16 per step.
    housing_speed = RewTerm(
        func=mdp.housing_speed,
        weight=-150.0,
        # Half the barrel's length (it runs 0.02-0.22 m from the needle tip in cyringe.xml).
        params={"lever_arm": 0.10},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.005)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    syringe_left_palm = DoneTerm(
        func=mdp.syringe_left_palm,
        params={
            "max_distance": 0.08,
            "distance_from_needle": common.GRIPPED_POINT_FROM_NEEDLE,
            "rest_position": common.GRIPPED_POINT_AT_REST,
        },
    )
    # Ends the episode of an env whose physics went NaN, which would otherwise stop the whole training run.
    # time_out=True because it is a cut-off, not a failure of the policy.
    non_finite_state = DoneTerm(
        func=mdp.non_finite_state, 
        time_out=True, 
        params={"object_cfg": SceneEntityCfg("syringe")}
    )

###############
# Environment #
###############

@configclass
class LeapXelaSyringeEnvCfg(ManagerBasedRLEnvCfg):
    """Grip the syringe's housing and push its plunger in with the thumb."""

    scene: SyringeSceneCfg = SyringeSceneCfg()
    # Domain randomization is on in all three of these by default; ``presets=fixed`` turns it off in all three.
    actions: SyringeActionPresetCfg = SyringeActionPresetCfg()
    observations: SyringeObservationPresetCfg = SyringeObservationPresetCfg()
    events: SyringeEventPresetCfg = SyringeEventPresetCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    decimation = 4  # 120 Hz physics / 4 = 30 Hz control, like the reorient task
    episode_length_s = 6.0
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120, physics_material=RigidBodyMaterialBaseCfg(static_friction=1.0, dynamic_friction=1.0)
    )

    def __post_init__(self):
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysicsCfg()

    def play_mode(self) -> None:
        """Point the play-mode camera at one hand."""
        super().play_mode()
        self.sim.default_visualizer_cfg = clone(common.VISUALIZER_CFG)
