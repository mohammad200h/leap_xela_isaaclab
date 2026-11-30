"""Build the SGS task-configuration bank for LEAP-XELA reorientation (Lesson 15).

    uv run python scripts/sgs/make_bank.py                       # Newton/MJWarp, runs without Isaac Sim
    uv run python scripts/sgs/make_bank.py --num_configs 32768   # the paper's manipulation N

1. Draw --candidates uniform cube orientations and drop each onto a hand held at home for 1 s.
2. Take the orientation each cube settled in, drop those again, and keep the ones that stay put:
   the "stable" (settled) starts.
3. Write assets/data/sgs/bank.pt (equal thirds near_goal / stable / uniform) and
   assets/data/sgs/eval_bank.pt (uniform starts and goals only: the original task, fresh seed).
"""

import argparse
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_configs", type=int, default=8192, help="bank size: total number of (start orientation, first goal) configurations, over all families")
parser.add_argument("--num_eval", type=int, default=1024)
parser.add_argument("--candidates", type=int, default=16384, help="start orientations to test on a still hand")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seconds", type=float, default=1.0)
parser.add_argument("--near_goal_angle", type=float, nargs=2, default=(0.3, 0.8), metavar=("LO", "HI"))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--out_dir", type=Path, default=None, help="default: <package>/assets/data/sgs")
args = parser.parse_args()

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_presets  # noqa: E402

from leap_xela_isaaclab.tasks.reorient.config.leap_xela import sgs_env_cfg  # noqa: E402
from leap_xela_isaaclab.tasks.reorient.config.leap_xela.env_cfg import LeapXelaReorientEnvCfg  # noqa: E402
from leap_xela_isaaclab.tasks.reorient.sgs import TaskBank, make_bank, measure_still_hand  # noqa: E402


def main() -> None:
    out_dir = args.out_dir or sgs_env_cfg.SGS_DATA
    cfg = resolve_presets(LeapXelaReorientEnvCfg(), selected=())
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.commands.object_pose.debug_vis = False
    env = ManagerBasedRLEnv(cfg)

    g = torch.Generator().manual_seed(args.seed)
    candidates = torch.randn(args.candidates, 4, generator=g)
    candidates = candidates / candidates.norm(dim=1, keepdim=True)
    t0 = time.time()
    drop1 = measure_still_hand(env, candidates, seconds=args.seconds)
    stable = drop1["final_quat"][drop1["settled"]]
    print(f"drop 1: {int(drop1['settled'].sum())}/{len(candidates)} uniform starts settled "
          f"({100 * drop1['settled'].float().mean():.1f} %), median turn {drop1['turned'].median():.2f} rad")
    # drop 2: start from the settled orientations. They should barely turn now.
    drop2 = measure_still_hand(env, stable, seconds=args.seconds)
    print(f"drop 2: {int(drop2['settled'].sum())}/{len(stable)} settled starts settle again "
          f"({100 * drop2['settled'].float().mean():.1f} %), median turn {drop2['turned'].median():.2f} rad "
          f"(measured in {time.time() - t0:.0f} s)")
    env.close()
    stable = stable[drop2["settled"]]  # keep only the ones that stayed put twice

    still = {"settled_fraction_drop1": float(drop1["settled"].float().mean()),
             "settled_fraction_drop2": float(drop2["settled"].float().mean()),
             "median_turn_drop1": float(drop1["turned"].median()), "median_turn_drop2": float(drop2["turned"].median()),
             "seconds": args.seconds, "candidates": args.candidates, "num_stable": len(stable)}
    bank = make_bank(args.num_configs, stable, near_goal_angle=tuple(args.near_goal_angle), seed=args.seed)
    bank.meta["still_hand"] = still
    eval_bank = make_bank(args.num_eval, stable, shares={"near_goal": 0.0, "stable": 0.0, "uniform": 1.0},
                          seed=args.seed + 1)
    eval_bank.meta["still_hand"] = still
    bank.save(out_dir / "bank.pt")
    eval_bank.save(out_dir / "eval_bank.pt")
    torch.save({"candidates": candidates, "drop1": drop1, "drop2": drop2}, out_dir / "still_hand.pt")
    for name, b in (("bank", bank), ("eval_bank", eval_bank)):
        counts = torch.bincount(b.family, minlength=3).tolist()
        print(f"wrote {out_dir / (name + '.pt')}: {len(b)} configs, " + ", ".join(
            f"{f}={c}" for f, c in zip(b.family_names, counts)))
    TaskBank.load(out_dir / "bank.pt")  # round-trip check


if __name__ == "__main__":
    main()
