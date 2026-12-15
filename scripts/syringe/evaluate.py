"""Score a syringe checkpoint on what the task asks for, not on its reward.

    uv run python scripts/syringe/evaluate.py --checkpoint logs/rsl_rl/leap_xela_syringe/<run>/model_299.pt

Plays the policy without exploration noise for one episode per environment and reports:

    success_rate       share of episodes that END with the plunger in and the housing gripped
    dropped_rate       share of episodes in which the syringe left the palm
    mean_fingers       average number of grip fingers (0 to 3) pressing on the housing at the end
    thumb_tip_share    share of the work done on the plunger that came from the thumb's last link. A policy can
                       earn the full reward by pushing with another finger, and only this number shows it.
    push_share         the same share for every link that did at least 1% of the work

``--plunger_damping`` makes the plunger harder to push than it was in training, to test how robust the policy is.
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


def make_evaluation_cfg(plunger_damping: float | None = None):
    """The training config plus one sensor: contact forces between every hand link and the plunger.

    Args:
        plunger_damping: resistance of the plunger [N·s/m]. None keeps the training value.
    """
    from isaaclab.sensors import ContactSensorCfg

    from leap_xela_isaaclab.tasks.syringe.config.leap_xela.env_cfg import LeapXelaSyringeEnvCfg

    env_cfg = LeapXelaSyringeEnvCfg()
    env_cfg.scene.plunger_contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*/(if|mf|rf|th)_(mp|bs|px|md|ds)",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Syringe/Geometry/housing/shaft"],
    )
    if plunger_damping is not None:
        env_cfg.scene.syringe.actuators["plunger"].damping = plunger_damping
    return env_cfg


def make_plain_env(env_cfg, num_envs: int, device: str) -> ManagerBasedRLEnv:
    """Build the environment with the default physics presets."""
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_tasks.utils.hydra import resolve_presets

    env_cfg = resolve_presets(env_cfg, selected=())
    env_cfg.scene.num_envs = num_envs
    env_cfg.sim.device = device
    return ManagerBasedRLEnv(env_cfg)


def load_policy(checkpoint: Path, env: ManagerBasedRLEnv, device: str):
    """Return (wrapped env, function from observations to the policy's noise-free actions)."""
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

    from leap_xela_isaaclab.tasks.syringe.config.leap_xela.agents.rsl_rl_ppo_cfg import LeapXelaSyringePPORunnerCfg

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


def evaluate(
    checkpoint: Path,
    num_envs: int = 1024,
    device: str = "cuda:0",
    make_env: Callable[[object, int], ManagerBasedRLEnv] | None = None,
    plunger_damping: float | None = None,
) -> dict:
    """Play one episode per environment and return the numbers described at the top of this file.

    Args:
        checkpoint: the ``model_*.pt`` file to score.
        num_envs: how many environments, and so episodes, to average over.
        device: where to run, e.g. ``"cuda:0"``.
        make_env: builds the environment from (config, num_envs). The notebook passes its own helper here.
        plunger_damping: resistance of the plunger [N·s/m]. None keeps the training value.
    """
    import torch

    from leap_xela_isaaclab.tasks.syringe.config.leap_xela import syringe_common as common
    from leap_xela_isaaclab.tasks.syringe.mdp import state

    env_cfg = make_evaluation_cfg(plunger_damping)
    env = make_env(env_cfg, num_envs) if make_env else make_plain_env(env_cfg, num_envs, device)
    wrapped_env, policy = load_policy(checkpoint, env, device)
    plunger_sensor = env.scene.sensors["plunger_contacts"]

    dropped = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
    work_per_link = torch.zeros(num_envs, len(plunger_sensor.body_names), device=env.device)
    observations = wrapped_env.get_observations()
    with torch.inference_mode():
        # Stop one step before the time limit: at the limit the env resets itself, and the final state is gone.
        for _ in range(int(env.max_episode_length) - 1):
            observations, _, _, _ = wrapped_env.step(policy(observations))
            # An env that dropped its syringe has started a second episode. Ignore it from here on.
            dropped |= env.termination_manager.get_term("syringe_left_palm")
            work_per_link += work_on_plunger_per_link(env) * (~dropped).unsqueeze(1)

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
    }
    if make_env is None:
        env.close()  # with make_env, the caller owns the env and may want to look at it
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--plunger_damping", type=float, help="resistance of the plunger [N·s/m], default: as trained")
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.num_envs, args.device, plunger_damping=args.plunger_damping)
    print(json.dumps(result, indent=2))
