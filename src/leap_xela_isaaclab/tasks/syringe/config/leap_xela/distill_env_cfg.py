"""Distillation of the syringe teacher into students that see only what the real setup can measure.

The teacher is a PPO policy trained on the Gated variant with privileged observations: the syringe's pose and
speed, the plunger's extension, the contact forces. The real hand has none of these. The students see:

    joints student   the 16 joint readings, their speeds and the last action          (LeapXelaSyringeDistillJointsEnvCfg)
    depth student    the same, plus a depth camera above the palm, looking down        (LeapXelaSyringeDistillDepthEnvCfg)

Both envs keep the teacher's observation group ``policy`` exactly as it was in training, because the teacher's
network and its input normalizer were fitted to that list of terms in that order. The student's groups are added
next to it. rsl_rl's distillation picks the groups by name (see agents/rsl_rl_distillation_cfg.py).
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import GaussianNoiseCfg, UniformNoiseCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from ... import mdp
from . import syringe_common as common
from .env_cfg import JOINT_POSITION_NOISE, JOINT_VELOCITY_NOISE
from .reward_design_env_cfg import LeapXelaSyringeGatedEnvCfg

###############
# Palm camera #
###############

PALM_CAMERA_HEIGHT = 0.25
"""Height of the camera above the palm [m]. A RealSense D435 sees nothing closer than about 0.2 m at its usual
depth resolution, and the fingertips rise up to 0.1 m above the palm, so do not go much lower with that camera.
(A D405 works from 0.07 m.)"""

PALM_CAMERA_FIELD_OF_VIEW = math.radians(50.0)
"""Horizontal and vertical field of view [rad]. From 0.25 m it covers about 0.23 m: the palm, the fingers and the
syringe, but not the ground beyond, which looks different in every env and would only distract the student.
Set it from your camera's intrinsics, and crop the real image to the same view."""

IMAGE_SIZE = 64
"""Width and height of the image [pixels]. Rendering 64x64 costs almost nothing next to the physics."""

MAX_DEPTH = 0.40
"""Depths are clipped here and divided by it, so 0..MAX_DEPTH becomes 0..1 [m]. Everything of interest is within
0.15-0.30 m of the camera; the ground, 0.5 m away, becomes a flat 1."""

DEPTH_NOISE = 0.01
"""Standard deviation of the noise added to each depth pixel, in the image's 0-1 units: 4 mm at MAX_DEPTH = 0.4 m.
A D435 has about 2 mm of noise at 0.25 m; the rest stands for everything else the simulator renders too cleanly."""

FRAMES_STACKED = 3
"""Number of recent depth images the student sees at once, newest last. The CNN student has no memory, and one
image cannot show which way the plunger or the syringe is moving."""

PALM_CAMERA_CFG = CameraCfg(
    prim_path="{ENV_REGEX_NS}/PalmCamera",
    # The "opengl" convention looks along the camera's -z. With no rotation, that is straight down.
    offset=CameraCfg.OffsetCfg(
        pos=(common.GRIPPED_POINT_AT_REST[0], 0.0, common.PALM_HEIGHT + PALM_CAMERA_HEIGHT),
        rot=(0.0, 0.0, 0.0, 1.0),
        convention="opengl",
    ),
    data_types=["distance_to_image_plane"],
    # A pinhole camera's field of view is 2 * atan(aperture / 2 / focal length); with focal length 1 the aperture
    # is 2 * tan(field of view / 2). Both are in the same (arbitrary) unit.
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=1.0,
        horizontal_aperture=2.0 * math.tan(PALM_CAMERA_FIELD_OF_VIEW / 2.0),
        clipping_range=(0.05, 1.0),
    ),
    width=IMAGE_SIZE,
    height=IMAGE_SIZE,
    # Newton's ray-traced renderer: runs on the GPU, with no Isaac Sim app.
    renderer_cfg=NewtonWarpRendererCfg(),
)
"""Depth camera fixed above the palm, looking straight down. Image rows run along the world's y axis (the barrel),
columns along x (the fingers)."""


##########################
# Student's observations #
##########################

@configclass
class StudentJointsCfg(ObsGroup):
    """What the real hand measures about itself: joint positions and speeds, and the action it last sent.

    The same terms and noise as the teacher's first three terms, so the two read the joints identically.
    """

    joint_pos = ObsTerm(
        func=mdp.joint_pos_limit_normalized,
        params={"asset_cfg": SceneEntityCfg("robot")},
        noise=UniformNoiseCfg(n_min=-JOINT_POSITION_NOISE, n_max=JOINT_POSITION_NOISE),
    )
    joint_vel = ObsTerm(
        func=mdp.joint_vel,
        scale=0.2,
        params={"asset_cfg": SceneEntityCfg("robot")},
        noise=UniformNoiseCfg(n_min=-JOINT_VELOCITY_NOISE, n_max=JOINT_VELOCITY_NOISE),
    )
    last_action = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class StudentDepthCfg(ObsGroup):
    """The last FRAMES_STACKED depth images from the palm camera, shape (num_envs, FRAMES_STACKED, 64, 64), 0 to 1.

    In a group of its own because rsl_rl's CNN model sends every 4-D group (envs, channels, height, width) through
    a CNN and concatenates every 2-D group to the CNN's output.
    """

    depth = ObsTerm(
        func=mdp.image_depth,
        params={
            "sensor_cfg": SceneEntityCfg("palm_camera"),
            "data_type": "distance_to_image_plane",
            "normalize": True,
            "max_depth": MAX_DEPTH,
            # (envs, channels, height, width), the layout PyTorch's convolutions take.
            "channel_first": True,
            "frame_stack": FRAMES_STACKED,
        },
        noise=GaussianNoiseCfg(std=DEPTH_NOISE),
    )

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True

################
# Environments #
################

def add_observation_group(env_cfg, group_name: str, group_cfg: ObsGroup) -> None:
    """Add ``group_cfg`` as ``group_name`` to every observation preset of ``env_cfg``.

    The task's observations are a preset (fixed / randomized / default), and the preset is only picked after
    ``__post_init__``, so a group added to just one of them could vanish.
    """
    observation_presets = env_cfg.observations
    for preset in (observation_presets.fixed, observation_presets.randomized, observation_presets.default):
        setattr(preset, group_name, group_cfg)


@configclass
class LeapXelaSyringeDistillJointsEnvCfg(LeapXelaSyringeGatedEnvCfg):
    """The Gated task with one more observation group, ``student``: the joints only."""

    def __post_init__(self):
        super().__post_init__()
        add_observation_group(self, "student", StudentJointsCfg())


@configclass
class LeapXelaSyringeDistillDepthEnvCfg(LeapXelaSyringeDistillJointsEnvCfg):
    """The joints student's env, plus the palm camera and a second student group, ``student_depth``."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.palm_camera = PALM_CAMERA_CFG
        add_observation_group(self, "student_depth", StudentDepthCfg())
