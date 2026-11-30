"""The core reorient command, with each episode's start orientation and first goal chosen by SGS from a bank.

Why a command term? Because of the order in which ``ManagerBasedRLEnv._reset_idx`` resets things:

    scene.reset -> events("reset") -> ... -> command_manager.reset -> ...

The core ``ReorientCommand.reset`` is the one place that

    (a) still knows how many goals the finished episode reached (``SuccessTracker.snapshot``, read before
        the new goal is drawn), and
    (b) draws the new episode's goal.

SGS needs exactly those two things: the outcome of the old configuration, and the choice of the new one.
So at every reset, this subclass

    1. records  success = (goals reached >= 1) for the configuration each finished env was playing
    2. draws    a new configuration per env, with SGS (or uniformly, for the baseline)
    3. writes   that configuration's start orientation onto the cube. The reset event already placed the
                cube at its default position + noise, with a random orientation; only the orientation changes.
    4. sets     that configuration's goal as the episode's first goal

Goals after the first one are still drawn uniformly by the parent class, as in the core task.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from isaaclab.utils import configclass

from isaaclab_tasks.core.reorient.mdp.commands import ReorientCommand
from isaaclab_tasks.core.reorient.mdp.commands_cfg import ReorientCommandCfg

from .bank import TaskBank
from .sampler import SGSParams, SGSSampler, UniformSampler

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

SAMPLERS = {"sgs": SGSSampler, "uniform": UniformSampler}

RECENT_SUCCESS_DECAY = 0.99
"""For the logged per-family success rate: at each reset, older episodes count this much less, so roughly
the last 1 / (1 - 0.99) = 100 resets matter."""


class SGSReorientCommand(ReorientCommand):
    """``ReorientCommand`` whose resets take the cube's start orientation and first goal from a ``TaskBank``,
    picking the bank configuration with SGS. See the module docstring for the four steps of a reset."""

    cfg: SGSReorientCommandCfg

    def __init__(self, cfg: SGSReorientCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        # The bank is built once, by a separate script, because building it needs its own running sim
        # (and every run you compare must use the same bank). Say so, instead of a bare FileNotFoundError.
        if not Path(cfg.bank_path).is_file():
            raise FileNotFoundError(
                f"SGS bank not found: {cfg.bank_path}\n"
                "Build it once, from the project folder, with:  uv run python scripts/sgs/make_bank.py"
            )
        self.bank = TaskBank.load(cfg.bank_path, device=self.device)

        # The sampler that picks each episode's configuration. "uniform" is the paper's baseline.
        if cfg.sampler not in SAMPLERS:
            raise ValueError(f"cfg.sampler must be one of {sorted(SAMPLERS)}, got {cfg.sampler!r}")
        params = SGSParams(cfg.history, cfg.target, cfg.concentration, cfg.temperature, cfg.epsilon)
        self.sampler = SAMPLERS[cfg.sampler](len(self.bank), params, device=self.device)

        # Which bank configuration each env is playing. -1 = none yet (before the first reset).
        self.config_id = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)

        # True only while the parent's reset draws a new episode's first goal. See _resample_command.
        self._drawing_first_goal = False

        # Our own random number generator, so the configuration draws are reproducible. Mix in the env's seed:
        # multi-GPU training gives each GPU process its own env seed (seed + rank). With cfg.seed alone, every
        # GPU would draw the same sequence of configurations.
        env_seed = env.cfg.seed if env.cfg.seed is not None else 0
        self._rng = torch.Generator(device=self.device).manual_seed(cfg.seed + env_seed)

        # For logging each family's recent success rate (see _log_recent_success_per_family).
        num_families = len(self.bank.family_names)
        self._family_indices = torch.arange(num_families, device=self.device)
        self._recent_episodes_per_family = torch.zeros(num_families, device=self.device)
        self._recent_successes_per_family = torch.zeros(num_families, device=self.device)

    def __str__(self) -> str:
        configs_per_family = torch.bincount(self.bank.family, minlength=len(self.bank.family_names)).tolist()
        family_sizes = ", ".join(
            f"{family_name}={num_configs}" for family_name, num_configs in zip(self.bank.family_names, configs_per_family)
        )
        sgs_summary = f"\tSGS: {len(self.bank)} configs ({family_sizes}), sampler={self.cfg.sampler}\n"
        return super().__str__() + sgs_summary

    # ------------------------------------------------------------------------------------------------------
    # Reset: the four steps of the module docstring
    # ------------------------------------------------------------------------------------------------------

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        env_ids = self._env_ids_as_tensor(env_ids)
        log = self._env.extras.setdefault("log", {})  # RSL-RL logs everything in extras["log"]

        self._record_finished_episodes(env_ids, log)                # 1
        new_config_ids = self._draw_next_configs(env_ids, log)      # 2
        self._set_start_orientation(env_ids, new_config_ids)        # 3
        return self._reset_parent_with_first_goal_from_bank(env_ids)  # 4

    def _env_ids_as_tensor(self, env_ids: Sequence[int] | slice | None) -> Sequence[int] | torch.Tensor:
        """The command manager may pass None (= every env) or a slice. Turn those into a tensor of env indices."""
        all_env_ids = torch.arange(self.num_envs, device=self.device)
        if env_ids is None:
            return all_env_ids
        if isinstance(env_ids, slice):
            return all_env_ids[env_ids]
        return env_ids

    def _record_finished_episodes(self, env_ids, log: dict) -> None:
        """Step 1: tell the sampler whether each finished episode solved its configuration."""
        played_config_ids = self.config_id[env_ids]

        # Only count real episodes. Skip:
        #  - envs that never played: the first env.reset() of all, where the config id is still -1 and no step
        #    has run yet;
        #  - envs whose physics blew up (the non_finite_state termination): that outcome says nothing about
        #    the policy.
        finished = (played_config_ids >= 0) & (self._env.episode_length_buf[env_ids] > 0)
        if "non_finite_state" in self._env.termination_manager.active_terms:
            physics_blew_up = self._env.termination_manager.get_term("non_finite_state")[env_ids]
            finished &= ~physics_blew_up

        # Success = the episode reached at least success_min_goals goals. Read now: the parent's reset clears it.
        goals_reached = self._success.snapshot(env_ids)
        success = goals_reached >= self.cfg.success_min_goals

        self.sampler.record(played_config_ids[finished], success[finished])
        self._log_recent_success_per_family(played_config_ids, finished, success, log)

    def _log_recent_success_per_family(self, played_config_ids, finished, success, log: dict) -> None:
        """Log each family's success rate over recently finished episodes, as ``SGS/success_<family>``.

        Why not just this reset's episodes: on most resets no episode of some family finishes, which would give
        0 / 0 = NaN. RSL-RL averages extras["log"] over a training iteration, and a single NaN would make the
        whole average NaN. So keep running counts that fade by RECENT_SUCCESS_DECAY at every reset instead.
        """
        # Family of each env's configuration. clamp_min(0): envs with no configuration (-1) still need a valid
        # index into the bank; ``finished`` excludes them below anyway.
        family_of_env = self.bank.family[played_config_ids.clamp_min(0)]

        # (num_reset_envs, num_families) bool: True where the env finished a real episode of that family.
        finished_in_family = (family_of_env[:, None] == self._family_indices) & finished[:, None]
        succeeded_in_family = finished_in_family & success[:, None]

        self._recent_episodes_per_family.mul_(RECENT_SUCCESS_DECAY).add_(finished_in_family.sum(dim=0))
        self._recent_successes_per_family.mul_(RECENT_SUCCESS_DECAY).add_(succeeded_in_family.sum(dim=0))

        # clamp_min: a family with no finished episode yet logs 0 instead of 0 / 0.
        recent_success_rate = self._recent_successes_per_family / self._recent_episodes_per_family.clamp_min(1e-6)
        for family_idx, family_name in enumerate(self.bank.family_names):
            log[f"SGS/success_{family_name}"] = recent_success_rate[family_idx]

    def _draw_next_configs(self, env_ids, log: dict) -> torch.Tensor:
        """Step 2: draw a configuration for each resetting env. Returns their ids, (len(env_ids),)."""
        probabilities = self.sampler.probabilities()  # (num_configs,)

        # replacement=True: draws are independent, so several envs can get the same configuration.
        new_config_ids = torch.multinomial(probabilities, len(env_ids), replacement=True, generator=self._rng)
        self.config_id[env_ids] = new_config_ids

        self._log_sampling(new_config_ids, probabilities, log)
        return new_config_ids

    def _log_sampling(self, new_config_ids: torch.Tensor, probabilities: torch.Tensor, log: dict) -> None:
        """Log what the sampler is drawing, per family and over the whole bank."""
        num_families = len(self.bank.family_names)

        # Total probability per family: the sum over the family's configurations.
        probability_per_family = torch.zeros(num_families, device=self.device)
        probability_per_family.index_add_(0, self.bank.family, probabilities)

        drawn_families = self.bank.family[new_config_ids]
        for family_idx, family_name in enumerate(self.bank.family_names):
            # share: the fraction of this reset's draws from the family. Noisy: only a few envs reset per step.
            log[f"SGS/share_{family_name}"] = (drawn_families == family_idx).float().mean()
            # mass: the sampler's total probability for the family. Smooth. Under uniform sampling it equals
            # the family's share of the bank (1/3 each with the default bank).
            log[f"SGS/mass_{family_name}"] = probability_per_family[family_idx]

        # How much of the bank has been played at least once, and the mean success rate of those configurations.
        tried = (self.sampler.count > 0).float()
        num_tried = tried.sum().clamp_min(1.0)  # avoids 0 / 0 before anything has been tried
        log["SGS/configs_tried"] = tried.mean()
        log["SGS/p_mean_tried"] = (self.sampler.success_rate() * tried).sum() / num_tried

    def _set_start_orientation(self, env_ids, new_config_ids: torch.Tensor) -> None:
        """Step 3: turn each resetting cube to its new configuration's start orientation.

        The reset event has already placed the cube: default position + noise, random orientation, default
        velocity (its ``velocity_range`` is empty). Keep its position and velocity; replace only the orientation.
        """
        # Copy first: root_pose_w is a view into the sim's own state buffer, and we must not edit that in place.
        pose = self.object.data.root_pose_w.torch[env_ids].clone()
        pose[:, 3:7] = self.bank.start_quat[new_config_ids]  # a root pose is (x, y, z, qx, qy, qz, qw)
        self.object.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)

    def _reset_parent_with_first_goal_from_bank(self, env_ids) -> dict[str, float]:
        """Step 4: run the parent's reset, but make it use the bank's goal as the episode's first goal.

        The parent's reset draws the first goal by calling ``_resample_command`` (below). Raise a flag so that
        this one call takes the goal from the bank. try/finally: lower the flag even if the parent raises,
        or every later goal would come from the bank too.
        """
        self._drawing_first_goal = True
        try:
            return super().reset(env_ids)
        finally:
            self._drawing_first_goal = False

    def _resample_command(self, env_ids: Sequence[int]):
        """Called by the parent for every new goal: at reset, and each time the cube reaches its goal."""
        # Let the parent do its usual work first: it counts the reached goal and draws a uniform new one.
        super()._resample_command(env_ids)
        # For the first goal of an episode, replace that uniform goal with the configuration's goal.
        if self._drawing_first_goal:
            self.quat_command_w[env_ids] = self.bank.goal_quat[self.config_id[env_ids]]


@configclass
class SGSReorientCommandCfg(ReorientCommandCfg):
    class_type: type = SGSReorientCommand

    bank_path: str = MISSING
    """``TaskBank`` file (``torch.save``) made by ``scripts/sgs/make_bank.py``."""
    sampler: str = "sgs"
    """``"sgs"`` or ``"uniform"`` (the paper's baseline: same bank, every configuration equally likely)."""
    success_min_goals: int = 1
    """An episode succeeds if it reaches at least this many goals (1 = the configuration's own goal)."""
    seed: int = 0
    """Seed for drawing configurations."""

    # SGS settings: the paper's values for manipulation (Sec. 3.2). See ``SGSParams`` for what each one does.
    history: int = 100
    """H: how many recent outcomes each configuration keeps."""
    target: float = 0.5
    """t: the success rate that is drawn most often."""
    concentration: float = 1.0
    """kappa: how narrow the hump around ``target`` is."""
    temperature: float = 2.0
    """T: flattens the probabilities; used as max(T, 1)."""
    epsilon: float = 1e-4
    """eps: keeps every configuration's probability above zero."""
