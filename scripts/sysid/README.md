# LEAP-XELA system identification

This folder fits the LEAP-XELA joint parameters (damping, armature, friction loss, link mass, delay) to recordings
from the real hand. The fit makes the simulated hand follow the same commands the way the real one did.
The fitted values are meant to replace the guessed ones in `LEAP_XELA_CFG`
(`src/leap_xela_isaaclab/assets/leap_xela.py`).

The fit runs in MuJoCo with DeepMind's [`mujoco.sysid`](https://github.com/google-deepmind/mujoco/blob/main/python/mujoco/sysid/README.md).
A second script then checks that the values carry over to Isaac Lab (Newton / MJWarp), which is what training uses.

## Quick start

```bash
# Fit on the real recordings (~12 min on 32 CPU threads, no GPU)
uv run python scripts/sysid/fit.py

# Quick pipeline check: 4 trials per split, 3 iterations (~15 s)
uv run python scripts/sysid/fit.py --max_trials 4 --max_iters 3

# Recovery test: fake recordings made in simulation from known parameters; the fit should find them again
uv run python scripts/sysid/fit.py --synthetic --max_trials 12 --max_iters 15

# Check the fitted values in Isaac Lab (uses a GPU; GPU 0 often runs other jobs)
CUDA_VISIBLE_DEVICES=1 uv run python scripts/sysid/replay_isaac.py \
    --result logs/sysid/<time>/identified_actuator.json

# Plot recorded vs simulated angles for every joint (one held-out trial per finger, Isaac Lab, fitted values);
# --also_mjcf adds the original MJCF values, --trial N picks another trial, --zoom START END sets the zoomed window
CUDA_VISIBLE_DEVICES=1 uv run python scripts/sysid/plot_replay.py \
    --result logs/sysid/<time>/identified_actuator.json --also_mjcf
```

Live view, with the hands moving in Newton's viewer and a matplotlib window scrolling the finger's joint angles:

```bash
CUDA_VISIBLE_DEVICES=1 uv run python scripts/sysid/live_replay.py \
    --result logs/sysid/<time>/identified_actuator.json --finger rf --also_mjcf
# --speed 0.25 plays 4x slower, --loop repeats, --history_s sets the plot's time window
```

The same live view in MuJoCo (the simulator the fit ran in; CPU only, MuJoCo's own viewer):

```bash
uv run python scripts/sysid/live_replay_mujoco.py \
    --result logs/sysid/<time>/identified_actuator.json --finger rf --also_mjcf
```

Each viewer shows up to three copies of the hand, all given the same commands:

- "recorded": placed at the real hand's measured pose every sample (the reference);
- "fitted": simulated with the fitted values;
- "original MJCF" (with `--also_mjcf`): simulated with the MJCF's original values, i.e. what training uses today.

In Isaac with the default camera, fitted is the far hand, recorded is front right, and original MJCF is front left.
In MuJoCo the hands stand in a row along +y in the order recorded, fitted, original MJCF.
The console prints each hand's position.

`plot_replay.py` saves `replay_<split>_trial<N>.png` (whole trials) and `..._zoom.png` (2 s of fast chirps, where
errors of a few degrees are visible) next to the result file.

`fit.py` writes `logs/sysid/<time>/`:

| File | Contents |
|---|---|
| `identified_actuator.json` | Per-joint values in Isaac Lab units (`damping`, `armature`, `friction`, `stiffness`), plus the per-finger mass multiplier, the delay, the fitted multipliers with confidence widths, and the error before and after on both splits |
| `report.html` | `mujoco.sysid`'s report: fit plots, parameter table, confidence intervals |
| `train.xml` | The MJCF with the fitted values written in |
| `params_x_0.yaml`, `params_x_hat.yaml`, `results.pkl`, `confidence.pkl` | `mujoco.sysid`'s raw results |

## Data

The data comes from `LeapXELA_Hardware_ws/ros_ws/demonstrations/sysid/export_<time>/` (pass another export with
`--export_dir`). The hardware recorder's `sysid_run.py` writes it.

- One `.pt` file per trial and an `index.json` listing them.
- In each trial, one finger follows an excitation path (slow drifts plus chirps) while the other fingers rest.
- The hand was palm up and level (`palm_orientation: horizontal`).
- Each file holds commands (`des_dof_pos`), measured angles (`dof_pos`) and measured velocities (`dof_vel`).
  They are sampled at 60 Hz, in sim angles and Isaac Lab's joint order.

Fit / check split:

- **Fit:** trials at speed scale 0.25 and 0.5 (58 trials).
- **Check (held out):** trials at speed 0.75 (15 trials). These are the fastest ones, so they test whether the fit
  holds for motions it did not see.

## What is fitted

There are 26 numbers. Damping, armature and friction loss are fitted as **multipliers of the MJCF values**, not as
raw values. Reason: the optimizer estimates slopes by finite differences with a step of about
1e-8 × max(1, |value|). On a raw armature of 1.5e-3 that step disappears in the contact solver's noise. On a
multiplier near 1 it is a usable step. `identified_actuator.json` contains both the multipliers and the
physical values.

| Parameter | Fitted for | Bounds |
|---|---|---|
| joint damping (Isaac `damping`) | 7 joint groups | ×0.05 – ×7.5 |
| armature | 7 joint groups | ×0.067 – ×13.4 |
| friction loss (Isaac `friction`) | 7 joint groups | ×0 – ×10 |
| link mass, with inertia scaled the same | 4 fingers (if, mf, rf, th) | ×0.5 – ×2 |
| delay | whole hand | 0 – 0.1 s |
| kp (Isaac `stiffness`) | **not fitted**, kept at 3.0 | |

- **Joint groups:** mcp, rot, pip and dip are each shared by the three long fingers, which are built from the same
  parts. The thumb has three groups: th_cmc, th_axl, and th_mcp with th_ipl.
- **kp is frozen.** With palm-up data only, a finger's sag under gravity is about mass × g × lever / kp, so mass
  and kp only show up as a ratio. The mass multiplier absorbs any kp error. Read it as (gravity torque / kp)
  relative to CAD, not as a measured mass. To fit both, record again with the palm sideways or with a known
  payload.
- **Damping is kd.** The MJCF position actuator has no velocity gain; its joint damping does that job. The
  commands are positions only, so passive damping and the drive's kd are the same term.

## How the fit compares simulation with the real hand

1. **Same pose.** The MJCF palm is pitched 17.7°. The sysid model levels it with the palm facing up, matching the
   recordings (`hand_model.load_level_hand_spec`).
2. **Same physics as training.** Timestep 1/240 s (Isaac `sim.dt` 1/120 with 2 MJWarp substeps), implicitfast,
   elliptic cone, impratio 10, 100 solver iterations.
3. **Same commands.** Each 60 Hz command is held until the next one, as the servos do.
4. **Start once tracking.** On the real hand, rf_mcp sticks at its rest pose (0.13 rad hyperextended) and breaks
   free 3–6 s into every rf trial. Joint parameters cannot reproduce that. So each trial starts at the first
   moment its moved joints have stayed within 0.15 rad of their commands for 1 s, from the measured position
   and velocity there (`recordings.start_once_tracking`). Only the rf trials are affected.
5. **Score only the moved joints.** Resting fingers carry little information, and the resting rf_mcp is
   misleading. th_ipl is never scored, because its hardware-to-sim zero is wrong on this hand.
6. **Least squares.** `mujoco.sysid` uses Gauss-Newton on the joint-angle error in radians, with the delay applied
   as a time shift of the simulated angles.

## Results (2026-12-09, `logs/sysid/2026-12-09_12-17-56`)

RMS joint-angle error on the 15 held-out trials:

| | original MJCF values | fitted |
|---|---|---|
| MuJoCo | 0.080 rad (4.6°) | **0.0067 rad (0.38°)** |
| Isaac Lab, Newton | 0.062 rad (3.6°) | **0.0093 rad (0.53°)** |

Isaac is worse than MuJoCo mostly on rf_mcp: 0.034 rad in Isaac against 0.020 in MuJoCo.

Fitted multipliers:

- **Damping:** ×0.18–0.40.
- **Armature:** ×1.4 on mcp, ×0.4–0.5 on the other finger joints; th_mcp+th_ipl at its lower bound.
- **Friction loss:** ×0.3–0.8 on the fingers, ×1.4–1.8 on th_cmc and th_mcp+th_ipl.
- **Mass:** if 0.58, mf 0.73, th 0.89, rf 1.82. rf is the odd one out; together with its sticking at rest, it
  points at something mechanical in the real ring finger.
- **Delay:** 0, at its bound. The recorder's 50 ms estimate was the servo's normal lag, which damping and armature
  already explain.

Recovery test: the planted values came back within about 1%, except thumb armature (up to 28% off). Treat the
thumb armature values as weakly constrained.

The 95% confidence widths in the report are optimistic: they assume neighbouring samples err independently. Use
them to rank how well each parameter is constrained, not as error bars.

## Known Isaac Lab / Newton issues

These affect training, not only this folder.

- **Training has double damping.** The USD import puts the MJCF's passive damping (0.2) into Newton's
  `joint_damping`. The ImplicitActuator then adds its own kd (0.2) as `joint_target_kd`. Training therefore runs
  with 0.4, while the MJCF means 0.2. `replay_isaac.py` zeroes the passive part with
  `write_joint_friction_coefficient_to_sim_index(joint_viscous_friction_coeff=0)`. Fitted damping only means
  the right thing in training once the training config does the same.
- **Self-collision filters are dropped.** Newton does not import the USD's `physics:filteredPairs`, so neighbouring
  finger links may collide in Isaac. This may explain part of the Isaac / MuJoCo gap on rf_mcp; it has not been
  checked.

## Not done yet

The fitted values are **not** applied to `LEAP_XELA_CFG`. Applying them means:

- per-group `{regex: value}` dicts in the ImplicitActuatorCfg;
- per-finger mass scaling;
- zeroing Newton's passive joint damping;
- then retraining and comparing against the current runs.

## Code

| File | Role |
|---|---|
| `src/leap_xela_isaaclab/sysid/hand_model.py` | Levels the palm, sets the training physics options, defines the joint groups |
| `src/leap_xela_isaaclab/sysid/recordings.py` | Loads the trials, `start_once_tracking`, the fit / check split, conversion to `mujoco.sysid` inputs |
| `src/leap_xela_isaaclab/sysid/parameters.py` | The fitted parameters, their bounds, and how each one is written into the MJCF |
| `src/leap_xela_isaaclab/sysid/fitting.py` | Model cache, per-trial scoring, delay, RMS per joint |
| `src/leap_xela_isaaclab/sysid/export.py` | Turns the multipliers into Isaac Lab values; writes `identified_actuator.json` |
| `scripts/sysid/fit.py` | The fit |
| `src/leap_xela_isaaclab/sysid/isaac_replay.py` | Isaac Lab replay shared by the scripts below (`ReplaySession` steps one sample at a time): level-palm scene, writing a parameter set per hand (and zeroing Newton's passive damping), replay loop, RMS |
| `scripts/sysid/replay_isaac.py` | Replays the held-out trials in Isaac Lab with the original MJCF values and with the fitted ones; prints the error table |
| `scripts/sysid/plot_replay.py` | Plots recorded vs simulated angles per joint, one trial per finger |
| `scripts/sysid/live_replay.py` | Live: hands moving in the Newton viewer, joint angles scrolling in a matplotlib window |
| `scripts/sysid/live_replay_mujoco.py` | The same live view in MuJoCo: one model holding all hands, MuJoCo's passive viewer |
| `src/leap_xela_isaaclab/sysid/live_plot.py` | The scrolling matplotlib window both live scripts use |

The fit needs `colorama`, `imageio` and `tabulate` for `mujoco.sysid` (already in `pyproject.toml`).
