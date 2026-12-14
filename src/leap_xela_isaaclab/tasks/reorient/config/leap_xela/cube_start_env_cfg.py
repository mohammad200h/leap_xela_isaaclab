"""Cube-start experiments: the base LEAP-XELA reorient task with a different cube orientation at reset.

Why: with the base reset (a fully random orientation), 24% of cubes tip off a frozen LEAP hand within 1 s,
and 96% of a trained policy's drops happen in that first second: the policy loses those episodes before
it can act. With this reset (flat, square to the hand up to 10 deg), 0.5% of cubes tip off a frozen hand.

    FlatStart   the cube lies flat on a random face, square to the hand up to a 10 deg twist (any of the 24
                ways a cube can lie flat). Goals stay fully random.

Runs use the reward experiments' PPO settings and length (2000 iterations), so they compare directly with
the Control runs in logs/rsl_rl/leap_xela_reorient_reward/.
"""

from isaaclab.utils import configclass

from leap_xela_isaaclab.tasks.reorient import mdp

from .env_cfg import LeapXelaReorientEnvCfg
from .reward_variants_env_cfg import LeapXelaRewardExperimentPPORunnerCfg


@configclass
class LeapXelaFlatStartEnvCfg(LeapXelaReorientEnvCfg):
    """The base task, with the cube starting flat on a random face, square to the hand up to a 10 deg twist."""

    def __post_init__(self):
        super().__post_init__()
        # `events` is still a preset holder here (default / reset_only / randomized; one is picked later by
        # resolve_presets), so the change goes into every preset's reset term.
        for preset_name in ("default", "reset_only", "randomized"):
            reset_object = getattr(self.events, preset_name).reset_object
            # Swap only the orientation rule: the position noise (pose_range) is kept, and velocity_range is
            # dropped because the flat reset always starts the cube at rest.
            reset_object.func = mdp.reset_cube_flat_with_random_face_and_yaw
            reset_object.params.pop("velocity_range", None)


@configclass
class LeapXelaCubeStartPPORunnerCfg(LeapXelaRewardExperimentPPORunnerCfg):
    """Same PPO settings and run length as the reward experiments; its own log folder."""

    experiment_name = "leap_xela_reorient_cube_start"
