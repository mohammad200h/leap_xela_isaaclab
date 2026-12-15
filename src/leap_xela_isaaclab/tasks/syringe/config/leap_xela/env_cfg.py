"""Syringe task for the LEAP-XELA hand: grip the housing with three fingers, 
push the plunger with the thumb.

Unlike the reorient task, which inherits its MDP from Isaac Lab's core task, 
every part is written out here.
"""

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
    """The events above, plus a new plunger resistance every episode."""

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


@configclass
class SyringeEventPresetCfg(PresetCfg):
    """``presets=randomized`` draws the plunger damping from PLUNGER_DAMPING_RANGE at every reset.

    The default keeps it fixed at PLUNGER_DAMPING (assets/syringe.py).
    """

    randomized = RandomizedEventCfg()
    fixed = EventCfg()
    default = fixed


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
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    # ``presets=randomized`` adds a random plunger damping per episode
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
