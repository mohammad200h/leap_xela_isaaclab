# `leap_xela_isaaclab.sysid`

This is the library code for identifying the LEAP-XELA joint parameters (damping, armature, friction loss, link mass,
delay) from real-hand recordings. It also replays the recordings in MuJoCo and Isaac Lab.

**How to run things, what the data is, the results and the known issues are in
[`scripts/sysid/README.md`](../../../scripts/sysid/README.md).** This file only maps the modules.

## Modules

| Module | What it holds | Imports Isaac Lab? |
|---|---|---|
| `hand_model.py` | The MuJoCo hand as the fit sees it: palm levelled and facing up (`load_level_hand_spec`), training physics options (`match_training_physics`), joint names and joint groups, which joints are unreliable (th_ipl) | no |
| `recordings.py` | Loading the exported trials (`load_trials`), skipping rf_mcp's stuck start (`start_once_tracking`), the fit / held-out split, picking one trial (`pick_trial`), turning a trial into `mujoco.sysid` inputs | no |
| `parameters.py` | The 26 fitted parameters as multipliers of the MJCF values, their bounds, and how each is written into the MjSpec | no |
| `fitting.py` | Glue to `mujoco.sysid`: compiled-model cache, per-trial scoring of only the moved joints, delay, RMS per joint | no |
| `export.py` | Multipliers to Isaac Lab actuator values; writes `identified_actuator.json` | no |
| `isaac_replay.py` | Isaac Lab (Newton) replay: level-palm scene, per-hand parameter writes (including zeroing Newton's passive damping), `ReplaySession` (one sample at a time, optional "recorded" playback hand), `replay`, RMS | **yes** |
| `live_plot.py` | The scrolling matplotlib window used by both live scripts | no |

## How they fit together

```
recordings ──► fitting ◄── parameters ◄── hand_model
                  │
        scripts/sysid/fit.py ──► export ──► identified_actuator.json
                                                 │
     isaac_replay (+ live_plot) ◄────────────────┤
       scripts/sysid/replay_isaac.py             │
       scripts/sysid/plot_replay.py              │
       scripts/sysid/live_replay.py              │
                                                 │
     hand_model + parameters (+ live_plot) ◄─────┘
       scripts/sysid/live_replay_mujoco.py
```

The modules marked "no" need only MuJoCo and NumPy / PyTorch. Import `isaac_replay` only in a script that calls
Isaac Lab's `launch_simulation`.
