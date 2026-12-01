"""Reward-engineering experiments: the base LEAP-XELA reorient task with one change each.

Why: training plateaus at about 0.37 goals per episode, with 15-19% of episodes ending in a drop from
iteration 500 on. Two suspected causes in the core reward:
  - a drop costs little. There is no penalty; it only ends the episode, which forfeits about 100 steps x
    +0.4 = 40 of discounted reward, against +250 for one goal.
  - the rotation term 1 / (error + 0.1) is nearly flat far from the goal, and with gamma 0.99 a goal more
    than about 3 s away is worth little now.

Each variant changes one thing, so its effect can be read against the control run (the base task as is):
    DropPenalty      -100 when the cube leaves the hand
    Gamma0995        PPO discount 0.99 -> 0.995 (agent config only; the env is the base one)
    Smooth           DeXtreme's smoothness penalties: change of action between steps, joint velocity
    Closeness        +0.5 x (pi - orientation error): the same pay for every radian closed

Units: Isaac Lab's reward manager multiplies every term by the control step (1/30 s). That scales all
terms alike, so a one-step event weighted -100 costs 0.4 of a goal (a one-step event weighted +250).
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from leap_xela_isaaclab.tasks.reorient import mdp

from .agents.rsl_rl_ppo_cfg import LeapXelaReorientPPORunnerCfg
from .env_cfg import LeapXelaReorientEnvCfg

# All runs are 2000 iterations: long enough to pass the base task's plateau, which it reaches by about
# iteration 1500-2000 (0.30 at 1500, 0.38 at 2000, then flat to 5000).
EXPERIMENT_ITERATIONS = 2000


@configclass
class LeapXelaDropPenaltyEnvCfg(LeapXelaReorientEnvCfg):
    """-100 on the step the cube leaves the hand (the object_out_of_reach termination)."""

    def __post_init__(self):
        super().__post_init__()
        # is_terminated_term pays 1 on the step one of the named terminations ends the episode; time-outs
        # never count. -100 is 2.5x the ~40 of future reward a drop already forfeits, and 0.4 of a goal:
        # enough to make drops clearly costly without making the policy afraid to turn the cube at all.
        self.rewards.drop_penalty = RewTerm(
            func=mdp.is_terminated_term,
            weight=-100.0,
            params={"term_keys": "object_out_of_reach"},
        )


@configclass
class LeapXelaSmoothEnvCfg(LeapXelaReorientEnvCfg):
    """DeXtreme's smoothness penalties (arXiv 2210.13702, Table 2), at DeXtreme's weights."""

    def __post_init__(self):
        super().__post_init__()
        # DeXtreme penalises the change of joint target between steps (weight -0.25). Our action is that
        # target rescaled to each joint's limits ([-1, 1] -> about +-1 rad on LEAP), so the change of
        # action is close to the change of target in radians, and the same weight applies.
        self.rewards.action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.25)
        self.rewards.joint_vel = RewTerm(
            func=mdp.joint_vel_l2, weight=-0.003, params={"asset_cfg": SceneEntityCfg("robot")}
        )


@configclass
class LeapXelaClosenessEnvCfg(LeapXelaReorientEnvCfg):
    """+0.5 x (pi - orientation error) next to the core 1 / (error + 0.1) term."""

    def __post_init__(self):
        super().__post_init__()
        # Weight 0.5 = the slope of 1 / (error + 0.1) at error 1.3 rad, where the policy plateaus: the new
        # term keeps that pull at every distance instead of fading to 0.14 per radian at 2.5 rad.
        self.rewards.orientation_closeness = RewTerm(
            func=mdp.orientation_closeness,
            weight=0.5,
            params={"command_name": "object_pose", "object_cfg": SceneEntityCfg("object")},
        )


@configclass
class LeapXelaRewardExperimentPPORunnerCfg(LeapXelaReorientPPORunnerCfg):
    """The tuned base PPO settings, 2000 iterations, all variants logged under one experiment folder."""

    max_iterations = EXPERIMENT_ITERATIONS
    experiment_name = "leap_xela_reorient_reward"


@configclass
class LeapXelaGamma0995PPORunnerCfg(LeapXelaRewardExperimentPPORunnerCfg):
    """Discount 0.99 -> 0.995: the policy looks about 200 steps (6.7 s) ahead instead of about 100 (3.3 s)."""

    def __post_init__(self):
        super().__post_init__()
        # The 2026-11-28 sweep rejected 0.998, but only with entropy_coef 0.002, whose action std ran away;
        # 0.995 with the now-tuned entropy_coef 0.001 is untested.
        self.algorithm.gamma = 0.995
