"""The LEAP-XELA reorient task with each episode's start orientation and first goal chosen from a bank by SGS.

Everything except the command term is the base task's: observations, actions, rewards, terminations,
events, physics. SGSReorientCommandCfg subclasses the core ReorientCommandCfg, so every setting the base
task put on its command is copied over.

Three variants, all on the same env class:
    LeapXelaSGSReorientEnvCfg           train with SGS on the three-family bank
    LeapXelaBankUniformReorientEnvCfg   the paper's baseline: the same bank, every configuration equally likely
    LeapXelaSGSEvalEnvCfg               evaluation: the original task (uniform starts and goals), fresh seed
"""

from pathlib import Path

from isaaclab.utils import configclass

from leap_xela_isaaclab.tasks.reorient.sgs import SGSReorientCommandCfg

from .agents.rsl_rl_ppo_cfg import LeapXelaReorientPPORunnerCfg
from .env_cfg import LeapXelaReorientEnvCfg

# parents[4] of this file is the package folder src/leap_xela_isaaclab/ (leap_xela -> config -> reorient -> tasks -> package).
SGS_DATA = Path(__file__).resolve().parents[4] / "assets/data/sgs"
BANK_PATH = SGS_DATA / "bank.pt"            # written by scripts/sgs/make_bank.py
EVAL_BANK_PATH = SGS_DATA / "eval_bank.pt"  # uniform starts and goals only: the original task, for evaluation


@configclass
class LeapXelaSGSReorientEnvCfg(LeapXelaReorientEnvCfg):
    """Train with SGS on the three-family bank."""

    sampler: str = "sgs"
    """``"sgs"`` or ``"uniform"``; passed on to the command."""
    bank_path: str = str(BANK_PATH)
    """The ``TaskBank`` file the command draws configurations from."""

    def __post_init__(self):
        # Run the base task's setup first: it sets the command's offsets (CUBE_REST_OFFSET, the goal marker, ...).
        super().__post_init__()
        base_command_cfg = self.commands.object_pose

        # Copy every setting of the base command, except class_type: that must stay SGSReorientCommandCfg's,
        # so the env builds an SGSReorientCommand instead of the plain ReorientCommand.
        inherited_settings = {
            name: getattr(base_command_cfg, name)
            for name in base_command_cfg.__dataclass_fields__
            if name != "class_type"
        }
        self.commands.object_pose = SGSReorientCommandCfg(
            **inherited_settings,
            bank_path=self.bank_path,
            sampler=self.sampler,
        )


@configclass
class LeapXelaBankUniformReorientEnvCfg(LeapXelaSGSReorientEnvCfg):
    """The paper's baseline: the same bank, every configuration equally likely."""

    sampler: str = "uniform"


@configclass
class LeapXelaSGSEvalEnvCfg(LeapXelaSGSReorientEnvCfg):
    """Evaluation: fresh uniform starts and goals (the original task), drawn uniformly."""

    sampler: str = "uniform"
    bank_path: str = str(EVAL_BANK_PATH)


# Same PPO settings as the tuned base task (entropy 0.001, gamma 0.99, clip_actions), so the comparison is fair.
# Only the log folder name differs, so the runs don't mix.
@configclass
class LeapXelaSGSPPORunnerCfg(LeapXelaReorientPPORunnerCfg):
    experiment_name = "leap_xela_reorient_sgs"


@configclass
class LeapXelaBankUniformPPORunnerCfg(LeapXelaReorientPPORunnerCfg):
    experiment_name = "leap_xela_reorient_bank_uniform"
