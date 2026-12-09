"""Fit the LEAP-XELA joint parameters to real-hand recordings with mujoco.sysid.

    uv run python scripts/sysid/fit.py                       # full fit on the export directory
    uv run python scripts/sysid/fit.py --max_trials 4 --max_iters 3     # quick check of the pipeline
    uv run python scripts/sysid/fit.py --synthetic           # recover known parameters from fake data

1. Load the recorded trials and start each one once its joints track (rf_mcp sticks at rest).
2. Fit on the speed 0.25 / 0.5 trials; hold the speed 0.75 ones out to check the result.
3. Fit damping, armature and friction loss per joint group, a mass multiplier per finger and one
   delay, by least squares on the joint-angle error (kp stays at the MJCF's 3.0).
4. Print the error per joint before and after, on both splits.
5. Write logs/sysid/<time>/: identified_actuator.json (values for Isaac Lab), mujoco.sysid's results
   (params_x_hat.yaml, confidence.pkl, the identified MJCF) and an HTML report.

With --synthetic the "recordings" are made in simulation from chosen parameters, so the fit's
answer can be checked against the truth before trusting it on real data.
"""

import argparse
import datetime
import logging
from pathlib import Path

import numpy as np
from mujoco import sysid

from leap_xela_isaaclab.sysid.export import confidence_half_widths, write_identified_actuator
from leap_xela_isaaclab.sysid.fitting import CachedModelBuilder, build_residual, rms_per_joint
from leap_xela_isaaclab.sysid.hand_model import TRAINING_NUM_SUBSTEPS, TRAINING_PHYSICS_DT, load_level_hand_spec
from leap_xela_isaaclab.sysid.parameters import DELAY_PARAMETER, build_parameters, read_nominal_hand
from leap_xela_isaaclab.sysid.recordings import (
    DEFAULT_EXPORT_DIR,
    build_model_sequences,
    load_trials,
    split_train_validation,
    start_once_tracking,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

# Finite-difference step for the slopes, on multipliers near 1. MuJoCo's default (1.5e-8) is below the
# contact solver's own noise; 1e-3 is a 0.1 % nudge, large enough to see and small enough to be local.
FINITE_DIFFERENCE_STEP = 1e-3

# Parameters the synthetic check plants in its fake recordings (multipliers, and delay in seconds).
SYNTHETIC_TRUTH: dict[str, float] = {
    "damping_x_mcp": 0.6, "damping_x_pip": 0.5, "damping_x_dip": 0.4, "damping_x_th_cmc": 0.7,
    "armature_x_mcp": 1.8, "armature_x_pip": 1.5,
    "friction_loss_x_mcp": 2.0, "friction_loss_x_dip": 0.5,
    "mass_x_if": 1.4, "mass_x_th": 1.2,
    DELAY_PARAMETER: 0.03,
}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--export_dir", type=Path, default=DEFAULT_EXPORT_DIR, help="directory with index.json and the trial .pt files")
parser.add_argument("--max_iters", type=int, default=30, help="Gauss-Newton iterations")
parser.add_argument("--max_trials", type=int, default=None, help="use only this many trials per split (quick runs)")
parser.add_argument("--synthetic", action="store_true", help="fit fake recordings made from SYNTHETIC_TRUTH")
parser.add_argument("--no_report", action="store_true", help="skip the HTML report")
parser.add_argument("--out_dir", type=Path, default=None, help="default: logs/sysid/<time>")


def pick_trials(trials: list, max_trials: int | None) -> list:
    """``max_trials`` trials spread over the fingers (round robin), or all of them."""
    if max_trials is None:
        return trials
    by_finger: dict[str, list] = {}
    for trial in trials:
        by_finger.setdefault(trial.finger, []).append(trial)
    picked = []
    while len(picked) < min(max_trials, len(trials)):
        for finger_trials in by_finger.values():
            if finger_trials and len(picked) < max_trials:
                picked.append(finger_trials.pop(0))
    return picked


def replace_with_simulated(model_sequences: sysid.ModelSequences, residual_fn, truth: sysid.ParameterDict):
    """The same trials, but with the joint angles the model produces under ``truth`` as the measurement.

    The residual function's predictions are already delayed and sampled at the measurement times,
    so they can stand in for a recording directly.
    """
    _, predictions, _ = residual_fn(truth.as_vector(), truth, return_pred_all=True)
    # One list per trial, with one predicted TimeSeries in each.
    simulated = [trial_predictions[0] for trial_predictions in predictions]
    return sysid.ModelSequences(
        name=model_sequences.name,
        spec=model_sequences.spec,
        sequence_name=model_sequences.sequence_name,
        initial_state=model_sequences.initial_state,
        control=model_sequences.control,
        sensordata=simulated,
    )


def print_rms_table(rms: dict[str, dict[str, dict[str, float]]]) -> None:
    """Per-joint RMS error (mrad) for each split, MJCF values vs fitted."""
    splits = list(rms)
    joints = list(rms[splits[0]]["mjcf"])
    # "orig MJCF" = the MJCF's original values, before fitting.
    header = "joint    " + "".join(f"{split + ' orig MJCF':>21}{split + ' fitted':>18}" for split in splits)
    print(header)
    for joint in joints:
        cells = "".join(f"{1000 * rms[split]['mjcf'][joint]:>21.1f}{1000 * rms[split]['fitted'][joint]:>18.1f}" for split in splits)
        print(f"{joint:<9}{cells}")
    means = "".join(
        f"{1000 * np.mean(list(rms[split]['mjcf'].values())):>21.1f}{1000 * np.mean(list(rms[split]['fitted'].values())):>18.1f}"
        for split in splits
    )
    print(f"{'mean':<9}{means}")


def main() -> None:
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    out_dir = args.out_dir or REPO_ROOT / "logs" / "sysid" / datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1-2. Trials, started once tracking, split into fit and check sets.
    trials = [start_once_tracking(trial) for trial in load_trials(args.export_dir)]
    train_trials, validation_trials = split_train_validation(trials)
    train_trials = pick_trials(train_trials, args.max_trials)
    validation_trials = pick_trials(validation_trials, args.max_trials)
    print(f"{len(train_trials)} trials to fit, {len(validation_trials)} held out")

    # The hand model and its parameters, starting at the MJCF values.
    spec = load_level_hand_spec()
    nominal = read_nominal_hand(spec)
    initial_parameters = build_parameters(nominal)
    model_builder = CachedModelBuilder()

    train_sequences = build_model_sequences("train", spec, train_trials)
    validation_sequences = build_model_sequences("validation", spec, validation_trials)
    train_residual = build_residual(initial_parameters, train_sequences, train_trials, model_builder)
    validation_residual = build_residual(initial_parameters, validation_sequences, validation_trials, model_builder)

    # --synthetic: swap the recordings for simulated ones made with SYNTHETIC_TRUTH.
    if args.synthetic:
        truth = initial_parameters.copy()
        for name, value in SYNTHETIC_TRUTH.items():
            truth[name].value[:] = value
        train_sequences = replace_with_simulated(train_sequences, train_residual, truth)
        validation_sequences = replace_with_simulated(validation_sequences, validation_residual, truth)
        train_residual = build_residual(initial_parameters, train_sequences, train_trials, model_builder)
        validation_residual = build_residual(initial_parameters, validation_sequences, validation_trials, model_builder)

    # 3. Fit.
    rms_before = {
        "train": rms_per_joint(train_residual, initial_parameters, train_trials),
        "validation": rms_per_joint(validation_residual, initial_parameters, validation_trials),
    }
    # Keep the start strictly inside the bounds: the bounded Gauss-Newton step can stall on one.
    # (All multipliers start at 1, inside every bound; this guards against a changed nominal.)
    start = initial_parameters.copy().move_off_bounds()
    fitted_parameters, result = sysid.optimize(
        initial_params=start,
        residual_fn=train_residual,
        optimizer="mujoco",
        max_iters=args.max_iters,
        eps=FINITE_DIFFERENCE_STEP,
    )

    # 4. Error before and after.
    rms = {
        split: {"mjcf": rms_before[split], "fitted": rms_per_joint(residual_fn, fitted_parameters, split_trials)}
        for split, residual_fn, split_trials in (
            ("train", train_residual, train_trials),
            ("validation", validation_residual, validation_trials),
        )
    }
    print_rms_table(rms)
    print(fitted_parameters.compare_parameters(
        initial_parameters.as_vector(), fitted_parameters.as_vector(),
        measured_params=truth.as_vector() if args.synthetic else None,
    ))

    # 5. Results.
    residuals_at_fit, _, _ = train_residual(fitted_parameters.as_vector(), fitted_parameters)
    half_widths = confidence_half_widths(fitted_parameters, residuals_at_fit, result.jac)
    notes = {
        "data": str(args.export_dir),
        "synthetic": str(args.synthetic),
        "train_trials": ", ".join(trial.name for trial in train_trials),
        "validation_trials": ", ".join(trial.name for trial in validation_trials),
        "physics": (
            f"MuJoCo, palm level and facing up, timestep {TRAINING_PHYSICS_DT / TRAINING_NUM_SUBSTEPS:.6f} s "
            "(Isaac Lab sim.dt 1/120 with 2 MJWarp substeps), implicitfast, elliptic cone, impratio 10"
        ),
        "kp": "not fitted; the mass multipliers absorb any kp error (palm-up data cannot tell them apart)",
        "delay": "fitted as a shift of the joint readings; apply it as a command delay in Isaac Lab",
    }
    write_identified_actuator(out_dir / "identified_actuator.json", fitted_parameters, nominal, half_widths, rms, notes)
    sysid.save_results(out_dir, [train_sequences], initial_parameters, fitted_parameters, result, train_residual)
    if not args.no_report:
        report = sysid.default_report(
            [train_sequences], initial_parameters, fitted_parameters, train_residual, result,
            title="LEAP-XELA joint identification", save_path=out_dir, generate_videos=False,
        )
        report.save(out_dir / "report.html")
    print(f"results in {out_dir}")


if __name__ == "__main__":
    main()
