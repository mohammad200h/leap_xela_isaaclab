"""Glue between the hand model, the recordings and ``mujoco.sysid``'s least-squares fit.

``mujoco.sysid`` measures how wrong a set of parameters is by replaying every trial with them and
comparing simulated joint angles with the measured ones (the "residual"). To get slopes it replays
each trial once more per parameter, each time with one parameter nudged.
"""

import collections
from collections.abc import Sequence

import mujoco
import numpy as np
from mujoco import sysid

from leap_xela_isaaclab.sysid.hand_model import JOINT_NAMES, UNRELIABLE_JOINTS, sensor_name
from leap_xela_isaaclab.sysid.parameters import DELAY_PARAMETER
from leap_xela_isaaclab.sysid.recordings import Trial


class CachedModelBuilder:
    """Compiles the hand for a parameter set, reusing the compiled model for a repeated set.

    ``mujoco.sysid`` replays the trials one at a time, and for each trial it compiles the model once
    per finite-difference column (27 here). Those 27 parameter sets are the same for every trial,
    so without a cache one slope estimate would compile 27 x 58 models (~80 s) instead of 27.
    """

    def __init__(self, max_models: int = 128):
        self._models: collections.OrderedDict[bytes, mujoco.MjModel] = collections.OrderedDict()
        self._max_models = max_models

    def __call__(self, parameters: sysid.ParameterDict, spec: mujoco.MjSpec) -> mujoco.MjModel:
        key = parameters.as_vector().tobytes()
        if key in self._models:
            self._models.move_to_end(key)
            return self._models[key]

        model = sysid.apply_param_modifiers(parameters, spec)
        self._models[key] = model
        if len(self._models) > self._max_models:
            self._models.popitem(last=False)
        return model


def scored_joint_weights(trial: Trial) -> np.ndarray:
    """(16,) weight per joint, in Isaac Lab (= model sensor) order: 1 on the joints the trial
    moved, 0 elsewhere.

    Why only the moved joints: the resting fingers do not tell much (they stand still) and one of
    them is misleading. rf_mcp at rest sits 0.13 rad below its command in every trial where rf is
    not excited, while the identical if_mcp and mf_mcp sit 0.04 rad below; when rf is excited it
    tracks like the others. That is a quirk of the resting real finger (stiction or a mechanical
    rest), not something the joint parameters can reproduce, so scoring it would bend the shared mcp
    values. Unreliable joints (th_ipl) are never scored.
    """
    return np.array([
        1.0 if joint in trial.moved_joints and joint not in UNRELIABLE_JOINTS else 0.0
        for joint in JOINT_NAMES
    ])


class TrialComparison:
    """Compares one trial's simulated and measured joint angles (``mujoco.sysid``'s
    ``modify_residual`` hook).

    - The simulated angles are shifted later in time by the fitted delay.
    - Only the joints that trial moved are scored (``scored_joint_weights``).
    - No normalisation: residuals stay in radians, so the reported errors are angles.

    ``mujoco.sysid`` calls this per trial without saying which trial; the measured TimeSeries it
    passes is the very object stored in the ModelSequences, so its ``id`` identifies the trial.
    """

    def __init__(self, parameters: sysid.ParameterDict, model_sequences: sysid.ModelSequences, trials: Sequence[Trial]):
        self._transform = sysid.SignalTransform(normalize=False)
        self._transform.delay("*_sensor", parameters[DELAY_PARAMETER])
        # A {sensor name: weight} dict, not an array: SignalTransform.apply tests the weights with
        # ``weights or default``, which an array cannot answer.
        self._weights_by_measurement = {
            id(measurement): dict(zip(map(sensor_name, JOINT_NAMES), scored_joint_weights(trial), strict=True))
            for measurement, trial in zip(model_sequences.sensordata, trials, strict=True)
        }

    def __call__(self, parameters, predicted, measured, model, return_pred_all, state=None):
        weights = self._weights_by_measurement[id(measured)]
        return self._transform.apply(
            parameters, predicted, measured, model, return_pred_all, state=state, sensor_weights=weights
        )


def build_residual(
    parameters: sysid.ParameterDict,
    model_sequences: sysid.ModelSequences,
    trials: Sequence[Trial],
    model_builder: CachedModelBuilder,
):
    """The residual function ``sysid.optimize`` minimizes: scored angle errors of every trial."""
    return sysid.build_residual_fn(
        models_sequences=[model_sequences],
        build_model=model_builder,
        modify_residual=TrialComparison(parameters, model_sequences, trials),
    )


def rms_per_joint(residual_fn, parameters: sysid.ParameterDict, trials: Sequence[Trial]) -> dict[str, float]:
    """Root-mean-square joint-angle error per joint, in radians, over the trials that moved it."""
    residuals, _, _ = residual_fn(parameters.as_vector(), parameters)

    squared_error_sum = np.zeros(len(JOINT_NAMES))
    num_scored_samples = np.zeros(len(JOINT_NAMES))
    for residual, trial in zip(residuals, trials, strict=True):
        # Each trial's residual is a flat (num_samples * 16) vector, row-major by sample, already
        # zero on the joints it does not score.
        per_sample = residual.reshape(-1, len(JOINT_NAMES))
        squared_error_sum += np.sum(per_sample**2, axis=0)
        num_scored_samples += len(per_sample) * scored_joint_weights(trial)

    return {
        joint: float(np.sqrt(squared_error_sum[column] / num_scored_samples[column]))
        for column, joint in enumerate(JOINT_NAMES)
        if num_scored_samples[column] > 0
    }
