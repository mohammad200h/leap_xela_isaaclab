"""Check that joint parameters fitted in MuJoCo carry over to Isaac Lab.

    uv run python scripts/sysid/replay_isaac.py --result logs/sysid/<time>/identified_actuator.json

scripts/sysid/fit.py fits the hand in MuJoCo. Training runs in Isaac Lab (Newton / MJWarp by default),
which imports the hand from USD and drives it with an ImplicitActuator, so the same numbers could
still behave differently there. This replays the recordings of one split in Isaac Lab twice, once
with the MJCF values and once with the fitted ones (see leap_xela_isaaclab.sysid.isaac_replay), and
prints the joint-angle error per joint next to MuJoCo's.
"""

import argparse
import json
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--result", type=Path, required=True, help="identified_actuator.json written by fit.py")
parser.add_argument("--split", choices=("train", "validation"), default="validation")
add_launcher_args(parser)
args_cli = parser.parse_args()

import numpy as np  # noqa: E402

from leap_xela_isaaclab.sysid.isaac_replay import (  # noqa: E402
    build_sim_and_scene,
    load_parameter_sets,
    palm_normal_tilt_degrees,
    replay,
    rms_per_joint,
    simulation_cfg,
)
from leap_xela_isaaclab.sysid.recordings import load_trials, split_train_validation, start_once_tracking  # noqa: E402

PARAMETER_SETS = ("mjcf", "fitted")


def print_rms_table(isaac_rms: dict, mujoco_rms: dict) -> None:
    """Per-joint RMS error in mrad (thousandths of a radian), Isaac next to MuJoCo, for both parameter sets."""
    print(f"{args_cli.split} trials: RMS joint-angle error, mrad")
    # "orig MJCF" = the MJCF's original values (what training uses today), before fitting.
    print(f"{'joint':<9}{'isaac orig MJCF':>17}{'mujoco orig MJCF':>18}{'isaac fitted':>14}{'mujoco fitted':>15}")
    for joint in isaac_rms["mjcf"]:
        cells = [
            isaac_rms["mjcf"][joint], mujoco_rms.get("mjcf", {}).get(joint, np.nan),
            isaac_rms["fitted"][joint], mujoco_rms.get("fitted", {}).get(joint, np.nan),
        ]
        print(f"{joint:<9}" + "".join(f"{1000 * value:>{width}.1f}" for value, width in zip(cells, (17, 18, 14, 15))))

    def mean(per_joint: dict) -> float:
        return 1000 * np.mean(list(per_joint.values())) if per_joint else np.nan

    means = [mean(isaac_rms["mjcf"]), mean(mujoco_rms.get("mjcf", {})), mean(isaac_rms["fitted"]), mean(mujoco_rms.get("fitted", {}))]
    print(f"{'mean':<9}" + "".join(f"{value:>{width}.1f}" for value, width in zip(means, (17, 18, 14, 15))))


def main() -> None:
    trials = [start_once_tracking(trial) for trial in load_trials()]
    trials = dict(zip(("train", "validation"), split_train_validation(trials), strict=True))[args_cli.split]
    parameter_sets = load_parameter_sets(args_cli.result)

    sim_cfg = simulation_cfg(args_cli.device)
    with launch_simulation(sim_cfg, args_cli):
        # Hands [0, num_trials) get the MJCF values, the next num_trials the fitted ones.
        sim, scene = build_sim_and_scene(sim_cfg, num_envs=len(PARAMETER_SETS) * len(trials))
        print(f"palm normal is {palm_normal_tilt_degrees(scene['robot']):.2f} deg from vertical")
        simulated = replay(
            sim, scene,
            trials=list(trials) * len(PARAMETER_SETS),
            parameter_sets=[parameter_sets[name] for name in PARAMETER_SETS for _ in trials],
        )

    num_trials = len(trials)
    isaac_rms = {
        name: rms_per_joint(simulated[:, index * num_trials:(index + 1) * num_trials], trials)
        for index, name in enumerate(PARAMETER_SETS)
    }
    mujoco_rms = json.loads(args_cli.result.read_text())["rms_error_rad"].get(args_cli.split, {})
    print_rms_table(isaac_rms, mujoco_rms)


if __name__ == "__main__":
    main()
