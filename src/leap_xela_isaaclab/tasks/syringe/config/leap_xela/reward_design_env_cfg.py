"""Reward-design experiments for the multi-step syringe task: grip first, then push.

Why: a trained policy pushes the plunger before its fingers close, and the thumb then shoves the whole syringe
along the palm. The base task stops this with a strong penalty on housing speed (``housing_speed``, -150).
These variants test two standard ways to teach a "first this, then that" order, each against the base task:

    Control        the base task as it is
    Gated          stage gating: reaching for the pad pays only while gripping, and the plunger pays once,
                   for each new depth reached while gripping (so pushing early spends that reward for good).
                   No housing_speed penalty: does the gating alone teach the order?
    GatedHousing   Gated, with the housing_speed penalty kept
    Curriculum     the base task, but half of all episodes start with the housing already gripped, from a
                   bank of states recorded from a scripted grasp (scripts/syringe/make_gripped_starts.py)

Units: Isaac Lab's reward manager multiplies every term by the control step (1/30 s), so weights are per second.
"""

from pathlib import Path

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from ... import mdp
from . import syringe_common as common
from .agents.rsl_rl_ppo_cfg import LeapXelaSyringePPORunnerCfg
from .env_cfg import LeapXelaSyringeEnvCfg

GRIPPED_START_BANK = Path(__file__).resolve().parents[4] / "assets/data/syringe/gripped_starts.pt"
"""Written by scripts/syringe/make_gripped_starts.py."""

GRIPPED_START_SHARE = 0.5
"""Share of episodes that start gripped in the Curriculum variant. The other half keeps the ordinary start, so
the grasp itself is still practised and the policy is scored on the ordinary start."""

PLUNGER_PROGRESS_WEIGHT = 20.0
"""What pushing the whole stroke in while gripping pays, once per episode.

The base task's pushed_while_gripping pays up to 4 per second for as long as the plunger stays in, about 20 over
the ~5 s left after the grasp, so this keeps the push worth about the same. Pushing before the grasp gains at
most about 15 steps of success, 15 x 5 / 30 = 2.5, which is far less than the 20 it spends.
"""


@configclass
class LeapXelaSyringeGatedEnvCfg(LeapXelaSyringeEnvCfg):
    """Stage-gated rewards, without the housing_speed penalty."""

    def __post_init__(self):
        super().__post_init__()
        # Stage 2 (find the pad) pays only once stage 1 (grip) holds.
        self.rewards.thumb_near_pad = RewTerm(
            func=mdp.thumb_near_pad_while_gripping, weight=1.0, params={"length_scale": 0.05}
        )
        # Stage 3 (push) pays for progress made while gripping, instead of for the plunger being in.
        self.rewards.pushed_while_gripping = None
        self.rewards.plunger_progress = RewTerm(
            func=mdp.PlungerDepthRecordWhileGripping,
            weight=PLUNGER_PROGRESS_WEIGHT,
            params={"full_extension": common.EXTENSION_RANGE[1]},
        )
        self.rewards.housing_speed = None


@configclass
class LeapXelaSyringeGatedHousingEnvCfg(LeapXelaSyringeGatedEnvCfg):
    """Stage-gated rewards, with the base task's housing_speed penalty kept."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.housing_speed = LeapXelaSyringeEnvCfg().rewards.housing_speed


@configclass
class LeapXelaSyringeCurriculumEnvCfg(LeapXelaSyringeEnvCfg):
    """The base task, with GRIPPED_START_SHARE of the episodes starting from a gripped state."""

    def __post_init__(self):
        super().__post_init__()
        # Added to every event preset (fixed, randomized, and default, which the config system may hold as a
        # separate copy of randomized): the preset is only picked after __post_init__.
        # Added after reset_hand and reset_syringe, so it runs after them and overwrites what they wrote.
        for preset in (self.events.fixed, self.events.randomized, self.events.default):
            preset.gripped_start = EventTerm(
                func=mdp.reset_some_to_gripped_start,
                mode="reset",
                params={"bank_path": str(GRIPPED_START_BANK), "share": GRIPPED_START_SHARE},
            )


@configclass
class LeapXelaSyringeDesignPPORunnerCfg(LeapXelaSyringePPORunnerCfg):
    """The base task's PPO settings, logged under logs/rsl_rl/leap_xela_syringe_design/."""

    experiment_name = "leap_xela_syringe_design"
