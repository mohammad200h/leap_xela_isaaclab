"""Record a bank of syringe start states in which the hand already grips the housing (for the Curriculum variant).

    uv run python scripts/syringe/make_gripped_starts.py

What happens:
  1. Build the ordinary syringe task, without domain randomization, with --num_envs envs. Each starts as in training: random syringe pose and
     plunger extension, fingers open, thumb back.
  2. Hold the hand open for --settle_seconds, so the dropped syringe comes to rest on the palm.
  3. Close the three grip fingers with a fixed, hand-written motion (the course's scripted grasp), thumb still
     back, so the plunger is not touched.
  4. Keep the envs where at least MIN_GRIPPING_FINGERS fingers press on the housing and the syringe never left
     the palm. Save their hand and syringe state to assets/data/syringe/gripped_starts.pt.
"""

import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=4096, help="how many grasps to try; the bank keeps the good ones")
parser.add_argument("--settle_seconds", type=float, default=0.7)
parser.add_argument("--grasp_seconds", type=float, default=1.5, help="the fingers close over 2/3 of this, then hold")
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--out", type=Path, default=None, help="default: <package>/assets/data/syringe/gripped_starts.pt")
args = parser.parse_args()

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_presets  # noqa: E402

from leap_xela_isaaclab.tasks.syringe.config.leap_xela import syringe_common as common  # noqa: E402
from leap_xela_isaaclab.tasks.syringe.config.leap_xela.env_cfg import LeapXelaSyringeEnvCfg  # noqa: E402
from leap_xela_isaaclab.tasks.syringe.config.leap_xela.reward_design_env_cfg import GRIPPED_START_BANK  # noqa: E402
from leap_xela_isaaclab.tasks.syringe.mdp import state  # noqa: E402
from leap_xela_isaaclab.tasks.syringe.mdp.events import GRIPPED_START_KEYS  # noqa: E402

# The grasp poses [rad] of the course's hand-written grasp (course/notebooks/syringe_demo.py), which succeeds
# ~98% of the time. Closed fingers aim past the barrel, so they keep squeezing it once they touch.
FINGERS_OPEN = {"mcp": 0.2, "pip": 0.4, "dip": 0.3}
FINGERS_CLOSED = {"mcp": 1.6, "pip": 1.5, "dip": 1.0}
THUMB_BACK = {"th_cmc": 0.06, "th_axl": 0.64, "th_mcp": 0.02, "th_ipl": 0.56}


def hand_pose(finger_curl: dict[str, float]) -> dict[str, float]:
    """Joint name -> angle [rad]: the same curl for index, middle and ring, the thumb back."""
    pose = dict(THUMB_BACK)
    for finger in state.GRIP_FINGERS:
        pose[f"{finger}_rot"] = 0.0
        for joint, angle in finger_curl.items():
            pose[f"{finger}_{joint}"] = angle
    return pose


def action_for(env: ManagerBasedRLEnv, pose: dict[str, float]) -> torch.Tensor:
    """The action that commands ``pose`` in every env, shape (num_envs, 16).

    The action term maps -1 to a joint's lower limit and +1 to its upper limit; this is the inverse.
    """
    hand = env.scene["robot"]
    angles = torch.tensor([pose[name] for name in hand.joint_names], device=env.device)
    lower, upper = hand.data.joint_limits.torch[0].unbind(dim=1)
    return (2 * (angles - lower) / (upper - lower) - 1).expand(env.num_envs, -1)


def move_hand(env: ManagerBasedRLEnv, start_pose: dict, end_pose: dict, seconds: float) -> torch.Tensor:
    """Blend the command from ``start_pose`` to ``end_pose`` over 2/3 of ``seconds``, then hold it.

    Returns which envs ended their episode on the way, shape (num_envs,). Those envs were reset by the env
    itself, so their final state is a fresh start, not a grasp.
    """
    num_steps = round(seconds / env.step_dt)
    num_blend_steps = max(1, round(num_steps * 2 / 3))
    start_action, end_action = action_for(env, start_pose), action_for(env, end_pose)
    episode_ended = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for step in range(num_steps):
        blend = min(1.0, (step + 1) / num_blend_steps)
        env.step((1 - blend) * start_action + blend * end_action)
        episode_ended |= env.reset_buf
    return episode_ended


def record_states(env: ManagerBasedRLEnv, keep: torch.Tensor) -> dict[str, torch.Tensor]:
    """The state of the envs in ``keep`` (shape (num_envs,)), in the layout of GRIPPED_START_KEYS, on the CPU."""
    hand = env.scene["robot"].data
    syringe = env.scene["syringe"].data
    root_pose = syringe.root_link_pose_w.torch.clone()
    root_pose[:, :3] -= env.scene.env_origins  # store positions in the env's frame
    bank = {
        "hand_joint_pos": hand.joint_pos.torch,
        "hand_joint_vel": hand.joint_vel.torch,
        "hand_joint_target": hand.joint_pos_target.torch,
        "syringe_root_pose": root_pose,
        "syringe_root_vel": syringe.root_vel_w.torch,
        "plunger_pos": syringe.joint_pos.torch,
        "plunger_vel": syringe.joint_vel.torch,
    }
    return {key: bank[key][keep].clone().cpu() for key in GRIPPED_START_KEYS}


def main() -> None:
    # 1. The ordinary task, on fixed physics: the task's default is domain randomization, but the bank in the
    #    repository was recorded without it, and the scripted grasp was tuned on fixed physics.
    env_cfg = resolve_presets(LeapXelaSyringeEnvCfg(), selected=("fixed",))
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    env = ManagerBasedRLEnv(env_cfg)
    env.reset()

    # 2-3. Settle, then grasp.
    open_pose, closed_pose = hand_pose(FINGERS_OPEN), hand_pose(FINGERS_CLOSED)
    ended = move_hand(env, open_pose, open_pose, args.settle_seconds)
    ended |= move_hand(env, open_pose, closed_pose, args.grasp_seconds)

    # 4. Keep the good grasps.
    num_fingers_gripping = (state.pressing_forces(env) > state.MIN_PRESSING_FORCE).sum(dim=1)
    keep = (num_fingers_gripping >= common.MIN_GRIPPING_FINGERS) & ~ended
    bank = record_states(env, keep)
    extension_mm = -bank["plunger_pos"][:, 0] * 1000
    print(
        f"kept {int(keep.sum())}/{args.num_envs} grasps ({keep.float().mean():.1%}); "
        f"{int(ended.sum())} episodes ended during the grasp; "
        f"plunger extension {extension_mm.min():.1f}-{extension_mm.max():.1f} mm"
    )

    out_path = args.out or GRIPPED_START_BANK
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, out_path)
    print(f"wrote {out_path}")
    env.close()


if __name__ == "__main__":
    main()
