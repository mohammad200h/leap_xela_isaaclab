"""The syringe task with a policy that cannot see the syringe, only feel it (Lessons 24-26).

The original task stays as it was. Its policy sees the syringe's pose and speed, the plunger's extension and the
contact forces: privileged information that the real hand does not have. Here the policy sees only what the real
hand could measure:

    joint positions and speeds, and the action it sent last    (as in the original)
    the deformation maps of the 18 tactile pads                 (new: sensors/gel_pads)

Each pad stands in for one XELA patch (4 fingertips, 11 finger links and finger bases, 3 palm patches), but is
simulated as a camera-based gel sensor, the way TactileSim (https://tactilesim.github.io/) simulates the Sharpa
fingertip. The idea is that touch tells the policy where the syringe is: which fingers hold it, where the barrel lies
on the palm, and when the thumb has found the plunger.

Training is PPO with an asymmetric actor-critic. The actor (the policy that will run on the hand) gets the group
``policy`` above. The critic, which only helps during training, gets the original privileged group ``critic``.

Two variants, which differ only in the actor's inputs:

    Tactile    joints + tactile pads       (LeapXelaSyringeTactileEnvCfg)
    Blind      joints only                 (LeapXelaSyringeBlindEnvCfg), the control: what does touch add?

Both use the Gated rewards (reward_design_env_cfg.py): the variant that learned to grip first and then push.
"""

from pathlib import Path

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import GaussianNoiseCfg, UniformNoiseCfg

from leap_xela_isaaclab.sensors.gel_pads import GelPadDeformation, read_collision_cylinders

from ... import mdp
from .env_cfg import JOINT_POSITION_NOISE, JOINT_VELOCITY_NOISE, ObservationsCfg
from .reward_design_env_cfg import LeapXelaSyringeGatedEnvCfg

################
# Tactile pads #
################

SYRINGE_MJCF_PATH = Path(__file__).resolve().parents[6] / "cyringe_model" / "cyringe.xml"
"""The syringe's source file, which scripts/assets/make_syringe_usd.py converts to the USD the physics uses."""

SYRINGE_SHAPES = read_collision_cylinders(SYRINGE_MJCF_PATH)
"""The syringe's five collision cylinders (nozzle, barrel, flange, rod, thumb pad), read from cyringe.xml: the same
shapes the physics collides with, so the pads feel exactly what the fingers touch."""

GEL_THICKNESS = 0.003
"""No pixel reads more than this [m]. A Sharpa-like gel is a few mm thick. The simulated pushes stay far below it
(under 1 mm), so it only catches rare frames in which the solver lets the syringe sink into the hand."""

GEL_LAYER = 0.0003
"""Thickness of the soft layer imagined on top of the hand's collision surface [m] (see ``gel_layer`` in
sensors/gel_pads/deformation.py). Without it a light touch is missed: the thumb pressing the plunger's pad with about
1 N sinks only some 10 micrometres into it, and that patch, half a millimetre across, falls between two pixels.
Measured on a Tactile policy's episodes (Lesson 24): with 0 mm the thumb tip's pad read 92 % of the thumb's touches on
the plunger, with 0.3 mm 99 %. The price: a pad also reads when the object comes within 0.3 mm without touching
(8 % of its readings instead of 6 %)."""

SATURATION_DEPTH = 0.0005
"""Push that reads tanh(1) = 0.76 [m]. With the gel layer, a bare touch is pressed GEL_LAYER deep and reads 0.54; a firm
grip (0.35 mm more) reads 0.86; an object 0.15 mm away from the pad 0.29."""

POOL_SIZE = 2
"""Each pad's image reaches the policy shrunk by 2 x 2 max-pooling: 1260 inputs instead of 5040. The pads keep their
fine pixels for the measurement itself, so a narrow contact is not missed between two pixels; only where exactly in
each 2 x 2 block it fell is lost."""

TACTILE_NOISE = 0.01
"""Standard deviation of the noise added to every pixel, in the 0-1 units of the reading. It is far below a bare touch
(0.54), and stops the policy from leaning on differences no real sensor would resolve."""

#######################
# What the actor sees #
#######################


@configclass
class BlindPolicyCfg(ObsGroup):
    """What the real hand measures about itself: joint positions and speeds, and the action it sent last.

    The same terms as the first three of the original policy, without noise (``presets=fixed``).
    """

    joint_pos = ObsTerm(func=mdp.joint_pos_limit_normalized, params={"asset_cfg": SceneEntityCfg("robot")})
    joint_vel = ObsTerm(func=mdp.joint_vel, scale=0.2, params={"asset_cfg": SceneEntityCfg("robot")})
    last_action = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.concatenate_terms = True


@configclass
class NoisyBlindPolicyCfg(BlindPolicyCfg):
    """The same, with the original task's noise on the joint readings (the default, domain-randomized preset)."""

    def __post_init__(self):
        super().__post_init__()
        # Without this the observation manager skips every noise term.
        self.enable_corruption = True
        self.joint_pos.noise = UniformNoiseCfg(n_min=-JOINT_POSITION_NOISE, n_max=JOINT_POSITION_NOISE)
        self.joint_vel.noise = UniformNoiseCfg(n_min=-JOINT_VELOCITY_NOISE, n_max=JOINT_VELOCITY_NOISE)


def tactile_pads_term(noisy: bool) -> ObsTerm:
    """The 18 pads' deformation maps after pooling, 1260 values from 0 to 1 (see POOL_SIZE and SATURATION_DEPTH)."""
    return ObsTerm(
        func=GelPadDeformation,
        params={
            "object_shapes": SYRINGE_SHAPES,
            "object_cfg": SceneEntityCfg("syringe"),
            "max_deformation": GEL_THICKNESS,
            "gel_layer": GEL_LAYER,
            "pool_size": POOL_SIZE,
            "saturation_depth": SATURATION_DEPTH,
        },
        noise=GaussianNoiseCfg(std=TACTILE_NOISE) if noisy else None,
        # The noise would make untouched pixels negative, which no pressed gel can be.
        clip=(0.0, 1.0),
    )


@configclass
class TactilePolicyCfg(BlindPolicyCfg):
    """The joints, plus the tactile pads."""

    tactile_pads = tactile_pads_term(noisy=False)


@configclass
class NoisyTactilePolicyCfg(NoisyBlindPolicyCfg):
    """The noisy joints, plus the tactile pads with noise."""

    tactile_pads = tactile_pads_term(noisy=True)


########################
# What the critic sees #
########################
# The original policy's observations, without noise: the critic only exists in simulation, so it may as well see
# the exact state. It has to be a fresh copy, not the one the original task's preset holds, because the env config
# is edited in place when the preset is resolved.


def set_observations(env_cfg, fixed_policy: ObsGroup, randomized_policy: ObsGroup) -> None:
    """Give every observation preset of ``env_cfg`` the actor group ``policy`` and the critic group ``critic``.

    The task's observations are a preset (fixed / randomized / default), and the preset is only picked after
    ``__post_init__``, so all three must be changed. ``default`` may be a separate copy of ``randomized``.
    """
    presets = env_cfg.observations
    for preset, policy_group in (
        (presets.fixed, fixed_policy),
        (presets.randomized, randomized_policy),
        (presets.default, randomized_policy),
    ):
        preset.policy = policy_group
        preset.critic = ObservationsCfg.PolicyCfg()


################
# Environments #
################


@configclass
class LeapXelaSyringeBlindEnvCfg(LeapXelaSyringeGatedEnvCfg):
    """The Gated task; the actor sees the joints only, the critic the full state."""

    def __post_init__(self):
        super().__post_init__()
        set_observations(self, fixed_policy=BlindPolicyCfg(), randomized_policy=NoisyBlindPolicyCfg())


@configclass
class LeapXelaSyringeTactileEnvCfg(LeapXelaSyringeGatedEnvCfg):
    """The Gated task; the actor sees the joints and the tactile pads, the critic the full state."""

    def __post_init__(self):
        super().__post_init__()
        set_observations(self, fixed_policy=TactilePolicyCfg(), randomized_policy=NoisyTactilePolicyCfg())
