"""Evaluate a reorient checkpoint on the original task: uniform cube starts and uniform goals (Lesson 16).

    uv run python scripts/sgs/evaluate.py --checkpoint logs/rsl_rl/leap_xela_reorient_sgs/<run>/model_4999.pt

Every policy (SGS, the same bank sampled uniformly, or the original task) is scored on the same thing:
``assets/data/sgs/eval_bank.pt``, fresh uniform (start, goal) pairs the training bank never contained,
drawn uniformly. The policy is deterministic (the Gaussian's mean).

Reports
    first_goal_success  share of episodes that reach their first goal (SGS's own success signal)
    goals_per_episode   goals reached per episode (what the core task's reward keeps asking for)
"""

import argparse
import json
from pathlib import Path


def evaluate(checkpoint: Path, num_envs: int = 1024, episodes_per_env: int = 3, device: str = "cuda:0",
             presets: tuple[str, ...] = (), make_env=None) -> dict:
    """Score ``checkpoint`` on the eval bank. ``make_env(cfg, num_envs)`` builds the env (default: plain)."""
    import torch

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

    from leap_xela_isaaclab.tasks.reorient.config.leap_xela.agents.rsl_rl_ppo_cfg import LeapXelaReorientPPORunnerCfg
    from leap_xela_isaaclab.tasks.reorient.config.leap_xela.sgs_env_cfg import LeapXelaSGSEvalEnvCfg

    cfg = LeapXelaSGSEvalEnvCfg()
    cfg.commands.object_pose.debug_vis = False
    if make_env is None:
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab_tasks.utils.hydra import resolve_presets

        cfg = resolve_presets(cfg, selected=tuple(presets))
        cfg.scene.num_envs, cfg.sim.device = num_envs, device
        env = ManagerBasedRLEnv(cfg)
    else:
        env = make_env(cfg, num_envs)
    agent = LeapXelaReorientPPORunnerCfg()
    agent.device = device
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = create_rsl_rl_runner(venv, agent, log_dir=None)
    runner.load(str(checkpoint))
    policy = runner.get_inference_policy(device=env.device)

    cmd = env.command_manager.get_term("object_pose")
    obs = venv.get_observations()
    counter = cmd.command_counter.clone()
    goals = episodes = 0
    with torch.inference_mode():
        for _ in range(episodes_per_env * int(env.max_episode_length)):
            obs, _, dones, _ = venv.step(policy(obs))
            done = dones.bool()
            # command_counter +1 per goal drawn; a reset sets it back to 1 (the new episode's first goal)
            goals += int(torch.where(done, 0, cmd.command_counter - counter).sum())
            episodes += int(done.sum())
            counter = cmd.command_counter.clone()
    s = cmd.sampler  # uniform sampler: it recorded success = (goals >= 1) for every finished episode
    result = {
        "checkpoint": str(checkpoint),
        "episodes": int(s.count.sum()),
        "first_goal_success": round(float(s.outcomes.sum() / s.count.sum().clamp_min(1)), 4),
        "goals_per_episode": round(goals / max(episodes, 1), 3),
    }
    env.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--episodes_per_env", type=int, default=3, help="run this many episode lengths")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--presets", nargs="*", default=[], help="e.g. randomized")
    args = parser.parse_args()
    res = evaluate(args.checkpoint, args.num_envs, args.episodes_per_env, args.device, tuple(args.presets))
    print(json.dumps(res, indent=2))
