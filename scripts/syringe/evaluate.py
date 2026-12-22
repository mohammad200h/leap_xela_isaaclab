"""Score a syringe checkpoint on what the task asks for, not on its reward.

    uv run python scripts/syringe/evaluate.py --checkpoint logs/rsl_rl/leap_xela_syringe/<run>/model_299.pt

    # a distilled student: name its task, so the env has the student's observations (and camera)
    uv run python scripts/syringe/evaluate.py --task LeapXelaIsaaclab-Syringe-Leap-Xela-Distill-Depth \
        --checkpoint logs/rsl_rl/leap_xela_syringe_distill/<run>/model_299.pt

Plays the policy without exploration noise for one episode per environment and reports:

    success_rate       share of episodes that END with the plunger in and the housing gripped
    dropped_rate       share of episodes in which the syringe left the palm
    mean_fingers       average number of grip fingers (0 to 3) pressing on the housing at the end
    thumb_tip_share    share of the work done on the plunger that came from the thumb's last link. A policy can
                       earn the full reward by pushing with another finger, and only this number shows it.
    push_share         the same share for every link that did at least 1% of the work
    housing_net_slide_mm                how far the gripped point of the barrel ended up from where it started,
                                        along the palm
    housing_path_mm                     total distance that point travelled along the palm, back and forth
    housing_speed_while_pushing_mm_s    its average speed along the palm while the plunger is going in. A
                                        perfect push holds the housing still, so this should be near 0.
    plunger_in_before_grip_mm           how far the plunger went in while fewer than MIN_GRIPPING_FINGERS fingers
                                        held the housing. Shows whether the policy grips first, then pushes.
    time_to_success_s                   time until the task was first done (plunger in, housing gripped),
                                        averaged over the episodes that got there

By default the policy is scored under the task's domain randomization (see env_cfg.py). ``--presets fixed`` scores
it on fixed physics instead.

``--plunger_damping`` makes the plunger harder to push than it was in training, to test how robust the policy is.
It needs ``--presets fixed``: under domain randomization every reset draws its own plunger damping, which would
silently replace the one given.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from isaaclab.envs import ManagerBasedRLEnv

THUMB_TIP_LINK = "th_ds"


def make_evaluation_cfg(plunger_damping: float | None = None, env_cfg=None):
    """The training config plus one sensor: contact forces between every hand link and the plunger.

    Args:
        plunger_damping: resistance of the plunger [N·s/m]. None keeps the training value.
        env_cfg: the task's env config, not yet resolved. None means the base task, LeapXelaSyringeEnvCfg.
    """
    from isaaclab.sensors import ContactSensorCfg

    from leap_xela_isaaclab.tasks.syringe.config.leap_xela.env_cfg import LeapXelaSyringeEnvCfg

    if env_cfg is None:
        env_cfg = LeapXelaSyringeEnvCfg()
    env_cfg.scene.plunger_contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*/(if|mf|rf|th)_(mp|bs|px|md|ds)",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Syringe/Geometry/housing/shaft"],
    )
    if plunger_damping is not None:
        env_cfg.scene.syringe.actuators["plunger"].damping = plunger_damping
    return env_cfg


def make_plain_env(env_cfg, num_envs: int, device: str, presets: tuple[str, ...] = ()) -> ManagerBasedRLEnv:
    """Build the environment with the given presets, e.g. ``("fixed",)``; the defaults for the rest."""
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_tasks.utils.hydra import resolve_presets

    env_cfg = resolve_presets(env_cfg, selected=presets)
    env_cfg.scene.num_envs = num_envs
    env_cfg.sim.device = device
    return ManagerBasedRLEnv(env_cfg)


def load_policy(checkpoint: Path, env: ManagerBasedRLEnv, device: str, agent_cfg=None):
    """Return (wrapped env, the policy: a model from observations to its noise-free actions).

    Args:
        agent_cfg: the runner config the checkpoint was trained with. None means the base task's PPO config.
            For a distillation checkpoint, the policy is the student.
    """
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

    from leap_xela_isaaclab.tasks.syringe.config.leap_xela.agents.rsl_rl_ppo_cfg import LeapXelaSyringePPORunnerCfg

    if agent_cfg is None:
        agent_cfg = LeapXelaSyringePPORunnerCfg()
    agent_cfg.device = device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = create_rsl_rl_runner(wrapped_env, agent_cfg, log_dir=None)
    runner.load(str(checkpoint))
    return wrapped_env, runner.get_inference_policy(device=env.device)


def work_on_plunger_per_link(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Work each hand link did this step pushing the plunger into the barrel [J], shape (num_envs, num_links)."""
    from leap_xela_isaaclab.tasks.syringe.mdp import state

    # The sensor reports the force on the link. The plunger feels the opposite force.
    force_on_plunger = -env.scene.sensors["plunger_contacts"].data.force_matrix_w.torch[:, :, 0, :]
    into_barrel = -state.barrel_direction(env).unsqueeze(1)
    pushing_force = (force_on_plunger * into_barrel).sum(dim=2).clamp(min=0.0)

    # The joint is negative when the plunger is out, so a positive joint velocity means it is moving in.
    inward_speed = env.scene["syringe"].data.joint_vel.torch[:, :1].clamp(min=0.0)
    return pushing_force * inward_speed * env.step_dt


PUSHING_SPEED = 0.01
"""The plunger counts as being pushed in while it moves inward faster than this [m/s]."""


class HousingMotion:
    """Follows the gripped point of the barrel along the palm over one episode per env.

    Only motion along the palm (x, y) counts: the syringe is dropped onto the palm at reset, and that fall is not
    the policy's doing. Positions are differenced step to step, so the numbers are the motion of the point the
    fingers hold, not of the centre of mass.
    """

    def __init__(self, env: ManagerBasedRLEnv):
        import torch

        self.start_xy = self.gripped_point_xy(env)
        self.previous_xy = self.start_xy.clone()
        self.path_length = torch.zeros(env.num_envs, device=env.device)
        self.distance_while_pushing = torch.zeros(env.num_envs, device=env.device)
        self.time_pushing = torch.zeros(env.num_envs, device=env.device)

    @staticmethod
    def gripped_point_xy(env: ManagerBasedRLEnv) -> torch.Tensor:
        """Position of the barrel's gripped point along the palm [m], shape (num_envs, 2)."""
        from leap_xela_isaaclab.tasks.syringe.config.leap_xela import syringe_common as common
        from leap_xela_isaaclab.tasks.syringe.mdp import state

        return state.point_on_barrel(env, common.GRIPPED_POINT_FROM_NEEDLE)[:, :2]

    def record_step(self, env: ManagerBasedRLEnv, ignore: torch.Tensor):
        """Add this step's motion. ``ignore`` marks envs whose episode already ended, shape (num_envs,)."""
        import torch

        # How far the gripped point moved this step. An env that was just reset jumps back to the spawn point,
        # which is why the ended envs are left out.
        current_xy = self.gripped_point_xy(env)
        step_distance = torch.linalg.norm(current_xy - self.previous_xy, dim=1) * (~ignore)
        self.previous_xy = current_xy

        # Same sign convention as in work_on_plunger_per_link: a positive joint velocity moves the plunger in.
        plunger_going_in = env.scene["syringe"].data.joint_vel.torch[:, 0] > PUSHING_SPEED

        self.path_length += step_distance
        self.distance_while_pushing += step_distance * plunger_going_in
        self.time_pushing += env.step_dt * plunger_going_in * (~ignore)

    def summary(self, env: ManagerBasedRLEnv, kept: torch.Tensor) -> dict:
        """Averages over the envs in ``kept``, shape (num_envs,), in mm and mm/s."""
        import torch

        net_slide = torch.linalg.norm(self.gripped_point_xy(env) - self.start_xy, dim=1)
        # Total distance over total time, so envs that pushed for longer weigh more.
        speed_while_pushing = self.distance_while_pushing[kept].sum() / self.time_pushing[kept].sum().clamp(min=1e-9)
        return {
            "housing_net_slide_mm": round(net_slide[kept].mean().item() * 1000, 2),
            "housing_path_mm": round(self.path_length[kept].mean().item() * 1000, 2),
            "housing_speed_while_pushing_mm_s": round(speed_while_pushing.item() * 1000, 2),
        }


class PushOrder:
    """Follows, per env over one episode, whether the plunger went in before the grip, and when success came."""

    def __init__(self, env: ManagerBasedRLEnv):
        import torch

        from leap_xela_isaaclab.tasks.syringe.mdp import state

        self.previous_extension = state.extension(env).clone()
        self.pushed_in_before_grip = torch.zeros(env.num_envs, device=env.device)
        # inf until the first success; the summary leaves those envs out
        self.first_success_time = torch.full((env.num_envs,), float("inf"), device=env.device)

    def record_step(self, env: ManagerBasedRLEnv, step: int, ignore: torch.Tensor):
        """Add this step. ``ignore`` marks envs whose episode already ended, shape (num_envs,)."""
        import torch

        from leap_xela_isaaclab.tasks.syringe.config.leap_xela import syringe_common as common
        from leap_xela_isaaclab.tasks.syringe.mdp import state

        # Inward travel of the plunger this step, counted only while the hand does not yet hold the housing.
        extension = state.extension(env)
        pushed_in = (self.previous_extension - extension).clamp(min=0.0)
        self.previous_extension = extension.clone()
        num_fingers_gripping = (state.pressing_forces(env) > state.MIN_PRESSING_FORCE).sum(dim=1)
        not_gripping = num_fingers_gripping < common.MIN_GRIPPING_FINGERS
        self.pushed_in_before_grip += pushed_in * not_gripping * (~ignore)

        # Time of the first successful step.
        successful = state.is_successful(env, common.PUSHED_IN_BELOW, common.MIN_GRIPPING_FINGERS) & ~ignore
        now = torch.full_like(self.first_success_time, (step + 1) * env.step_dt)
        self.first_success_time = torch.where(
            successful, torch.minimum(self.first_success_time, now), self.first_success_time
        )

    def summary(self, kept: torch.Tensor) -> dict:
        """Averages over the envs in ``kept``, shape (num_envs,), in mm and s."""
        reached_success = kept & self.first_success_time.isfinite()
        return {
            "plunger_in_before_grip_mm": round(self.pushed_in_before_grip[kept].mean().item() * 1000, 2),
            "time_to_success_s": round(self.first_success_time[reached_success].mean().item(), 3),
        }


def evaluate(
    checkpoint: Path,
    num_envs: int = 1024,
    device: str = "cuda:0",
    make_env: Callable[[object, int], ManagerBasedRLEnv] | None = None,
    plunger_damping: float | None = None,
    presets: tuple[str, ...] = (),
    env_cfg=None,
    agent_cfg=None,
    observation_filter: Callable | None = None,
) -> dict:
    """Play one episode per environment and return the numbers described at the top of this file.

    Args:
        checkpoint: the ``model_*.pt`` file to score.
        num_envs: how many environments, and so episodes, to average over.
        device: where to run, e.g. ``"cuda:0"``.
        make_env: builds the environment from (config, num_envs). The notebook passes its own helper here.
        plunger_damping: resistance of the plunger [N·s/m]. None keeps the training value.
        presets: preset names to switch on, e.g. ``("fixed",)`` for no domain randomization. Ignored when
            ``make_env`` is given, which then decides the presets itself.
        env_cfg: the env config of the task the checkpoint was trained on. None means the base task.
        agent_cfg: the runner config it was trained with. None means the base task's PPO config.
        observation_filter: changes the observations before the policy sees them (a TensorDict of the
            observation groups in, the same out), e.g. to black out a camera and see whether the policy uses it.
            None passes them unchanged.
    """
    import torch

    if plunger_damping is not None and make_env is None and "fixed" not in presets:
        raise ValueError(
            f"plunger_damping={plunger_damping} needs presets=('fixed',): with domain randomization (the default) "
            f"every reset draws its own plunger damping and would replace it. Got presets={presets}."
        )

    from leap_xela_isaaclab.tasks.syringe.config.leap_xela import syringe_common as common
    from leap_xela_isaaclab.tasks.syringe.mdp import state

    env_cfg = make_evaluation_cfg(plunger_damping, env_cfg)
    env = make_env(env_cfg, num_envs) if make_env else make_plain_env(env_cfg, num_envs, device, presets)
    wrapped_env, policy = load_policy(checkpoint, env, device, agent_cfg)
    plunger_sensor = env.scene.sensors["plunger_contacts"]

    dropped = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
    work_per_link = torch.zeros(num_envs, len(plunger_sensor.body_names), device=env.device)
    housing_motion = HousingMotion(env)
    push_order = PushOrder(env)
    observations = wrapped_env.get_observations()
    with torch.inference_mode():
        # Stop one step before the time limit: at the limit the env resets itself, and the final state is gone.
        for step in range(int(env.max_episode_length) - 1):
            policy_input = observation_filter(observations.clone()) if observation_filter else observations
            observations, _, dones, _ = wrapped_env.step(policy(policy_input))
            # A student with memory (GRU) must forget the old episode where a new one starts. No-op otherwise.
            policy.reset(dones)
            # An env that dropped its syringe has started a second episode. Ignore it from here on.
            dropped |= env.termination_manager.get_term("syringe_left_palm")
            work_per_link += work_on_plunger_per_link(env) * (~dropped).unsqueeze(1)
            housing_motion.record_step(env, ignore=dropped)
            push_order.record_step(env, step, ignore=dropped)

        succeeded = state.is_successful(env, common.PUSHED_IN_BELOW, common.MIN_GRIPPING_FINGERS) & ~dropped
        num_fingers = (state.pressing_forces(env) > state.MIN_PRESSING_FORCE).sum(dim=1).float()
        extension_mm = state.extension(env) * 1000

    work_share = work_per_link.sum(dim=0) / work_per_link.sum().clamp(min=1e-9)
    share_by_link = dict(zip(plunger_sensor.body_names, work_share.tolist()))
    result = {
        "checkpoint": str(checkpoint),
        "episodes": num_envs,
        "success_rate": round(succeeded.float().mean().item(), 4),
        "dropped_rate": round(dropped.float().mean().item(), 4),
        "mean_fingers": round(num_fingers.mean().item(), 2),
        "mean_extension_mm": round(extension_mm.mean().item(), 2),
        "thumb_tip_share": round(share_by_link[THUMB_TIP_LINK], 3),
        "push_share": {link: round(share, 3) for link, share in share_by_link.items() if share >= 0.01},
        **housing_motion.summary(env, kept=~dropped),
        **push_order.summary(kept=~dropped),
    }
    if make_env is None:
        env.close()  # with make_env, the caller owns the env and may want to look at it
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--task",
        default="LeapXelaIsaaclab-Syringe-Leap-Xela",
        help="task id the checkpoint was trained on; its env and runner configs are used",
    )
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--plunger_damping", type=float, help="resistance of the plunger [N·s/m]; needs --presets fixed")
    parser.add_argument(
        "--presets", nargs="*", default=[], help="preset names to switch on; 'fixed' turns domain randomization off"
    )
    args = parser.parse_args()

    import leap_xela_isaaclab.tasks  # noqa: F401  registers the task ids
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    result = evaluate(
        args.checkpoint,
        args.num_envs,
        args.device,
        plunger_damping=args.plunger_damping,
        presets=tuple(args.presets),
        env_cfg=load_cfg_from_registry(args.task, "env_cfg_entry_point"),
        agent_cfg=load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point"),
    )
    result["task"] = args.task
    result["presets"] = args.presets
    print(json.dumps(result, indent=2))
