# leap_xela_isaaclab

In-hand cube reorientation with the **LEAP-XELA hand** in Isaac Lab 3.0.

The task is Isaac Lab's core manager-based Allegro reorientation task (`Isaac-Reorient-Cube-Allegro`) with the
Allegro hand swapped for LEAP-XELA. The observations, actions, goal command, rewards, terminations, timestep and
episode length are all inherited unchanged from `ReorientManagerEnvBaseCfg`. This package only supplies the hand, the
cube and the hand-specific numbers.

| Task ID | Workflow | Agent |
|---|---|---|
| `LeapXelaIsaaclab-Reorient-Leap-Xela` | manager-based | RSL-RL PPO (Allegro's settings, tuned: see below) |
| `LeapXelaIsaaclab-Reorient-Leap-Xela-Touch` | manager-based, + XELA fingertip touch in the observation | RSL-RL PPO |
| `LeapXelaIsaaclab-Reorient-Leap-Xela-SGS` | manager-based, start + first goal chosen by [SGS](#success-guided-sampling-sgs) | RSL-RL PPO (same settings) |
| `LeapXelaIsaaclab-Reorient-Leap-Xela-SGS-BankUniform` | as above, but every bank configuration equally likely (baseline) | RSL-RL PPO (same settings) |

The hand model comes from [leapXELA_model](https://github.com/mohammad200h/leapXELA_model) (MuJoCo/MJCF), converted
to USD.

> **Status:** the task builds, registers and trains end to end on the default Newton/MJWarp backend (smoke-tested:
> 5 PPO iterations, 64 envs). A full training run has not been done yet, and the other physics backends are untested.

## Installation

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and an Isaac Lab 3.0 source checkout next to
this project (`../IsaacLab`). `pyproject.toml` points to it through editable relative paths in `[tool.uv.sources]`, so
update those if either folder moves.

```bash
uv sync
```

The default environment uses the Newton backend and does not install Isaac Sim. For other backends or tools, add the
matching extra, e.g. `uv run --extra isaacsim ...` or `uv run --extra rerun ...`. `pyproject.toml` lists them all.

The MuJoCo model is expected at `leapXELA_model/` in the project root (a separate git repository):

```bash
git clone git@github.com:mohammad200h/leapXELA_model.git
```

## Quick start

```bash
# Check the task is registered and see its presets
uv run isaaclab list_envs --show_presets

# Look at the environment (opens a window)
uv run isaaclab zero_agent --task LeapXelaIsaaclab-Reorient-Leap-Xela --num_envs 16 --viz newton_gl

# Smoke test: a few training iterations, no window (about 30 s)
uv run isaaclab train --rl_library rsl_rl --task LeapXelaIsaaclab-Reorient-Leap-Xela --num_envs 64 --max_iterations 5
```

All commands below are run from the project root. If `uv run` is unavailable, call the environment's executable
directly, e.g. `.venv/bin/isaaclab train ...`.

## Viewing the environment and assets

Nothing is drawn unless you pass `--viz` (short for `--visualizer`), so training runs without a window by default.

| `--viz` value | What it is | Install |
|---|---|---|
| `newton_gl` | Newton's OpenGL viewer, a desktop window | included (default environment) |
| `rerun` | [Rerun](https://rerun.io) viewer, can scrub back through time | `--extra rerun` |
| `viser` | Web viewer in the browser | `--extra viser` |
| `kit` | Isaac Sim's viewport | `--extra isaacsim` and `physics=isaacsim_physx` |

Several can be combined without spaces, e.g. `--viz newton_gl,rerun`. Use `--max_visible_envs N` to draw only the first
N environments when running many.

### The full environment (hand, cube and goal marker)

```bash
# Zero actions: the fingers go to the middle of their joint ranges and the cube settles in the palm
uv run isaaclab zero_agent   --task LeapXelaIsaaclab-Reorient-Leap-Xela --num_envs 16 --viz newton_gl

# Random actions: checks the joints move and the cube collides with the fingers
uv run isaaclab random_agent --task LeapXelaIsaaclab-Reorient-Leap-Xela --num_envs 16 --viz newton_gl

# With domain randomisation on
uv run isaaclab random_agent --task LeapXelaIsaaclab-Reorient-Leap-Xela --num_envs 16 --viz newton_gl presets=randomized
```

The cube with coloured faces beside the hand is the goal marker. Match its faces to the real cube's to read the target
orientation. It is drawn only, so it has no physics.

### The hand on its own

`mjcf_to_usd.py` opens the converted hand USD in Newton's viewer without the task. Use the side panel to show the
collision shapes and joints, which is the quickest way to check that the conversion kept the bodies, joints and
colliders:

```bash
uv run python scripts/assets/mjcf_to_usd.py --view-only     # view the existing USD
uv run python scripts/assets/mjcf_to_usd.py --cam-dist 0.3  # re-convert, then view closer up
```

### Inspecting and editing the USD in Isaac Sim

Isaac Sim is the GUI for viewing **and editing** USD assets, physics included. It is not installed by default
(`isaacsim[all,extscache]==6.2.0.0`, a download of several GB):

```bash
uv sync --extra isaacsim           # once
uv run --extra isaacsim isaacsim   # launch the Isaac Sim app
```

The first launch can take more than ten minutes while it downloads extensions, and it asks you to accept the NVIDIA
Omniverse EULA. Set `OMNI_KIT_ACCEPT_EULA=yes` to accept it without the prompt.

**Viewing an asset:** use *File → Open* and pick one of these:

- `src/leap_xela_isaaclab/assets/data/leap_xela/leapXELA.usda`: the hand
- `src/leap_xela_isaaclab/assets/data/cube/cube.usda` or `goal_cube.usda`: the cubes

The panels you need:

| Panel | Use it to |
|---|---|
| **Stage** | Browse the prim tree: `/leapXELA/Geometry/palm/...` holds the links, collision meshes and joints |
| **Property** | Read or change the selected prim: mass and inertia, joint limits, drive stiffness/damping, collider approximation |
| **Layer** | See which file an edit is written to (see "Editing without losing your changes" below) |
| Viewport *eye* menu → *Show By Type* → *Physics* | Draw colliders and joints on top of the meshes |
| *Play* button | Simulate the asset on its own, to check it holds together and collides as expected |

In USD, joint limits are stored in **degrees**, not radians. For example, `if_dip`'s upper limit reads `116.99...`.

**Viewing the live training scene:** the Kit visualizer opens a running task in Isaac Sim's interface, with all the
cloned envs in the Stage panel:

```bash
uv run --extra isaacsim isaaclab zero_agent --task LeapXelaIsaaclab-Reorient-Leap-Xela --num_envs 4 \
    --viz kit physics=isaacsim_physx
```

This runs on Isaac Sim's PhysX rather than the default Newton/MJWarp backend, so the behaviour can differ slightly
from training. Kit can't be combined with standalone `physics=ovphysx`.

#### Editing without losing your changes

`leapXELA.usda` and its `Payload/` files are **generated**. Rerunning `mjcf_to_usd.py` overwrites them, along with any
edit saved into them. Keep your edits in a separate file that layers on top of the generated one instead:

1. Create `src/leap_xela_isaaclab/assets/data/leap_xela/leap_xela_edits.usda`:

   ```usda
   #usda 1.0
   (
       defaultPrim = "leapXELA"
       metersPerUnit = 1
       kilogramsPerUnit = 1
       upAxis = "Z"
       subLayers = [@./leapXELA.usda@]
   )
   ```

2. Open **`leap_xela_edits.usda`** in Isaac Sim, make your changes and save. The edits are written to this file only.
   The Layer panel shows it as the edit target. `leapXELA.usda` stays untouched.
3. Point the task at it in `assets/leap_xela.py`:

   ```python
   LEAP_XELA_USD_PATH = LEAP_XELA_ISAACLAB_ASSETS_DIR / "leap_xela" / "leap_xela_edits.usda"
   ```

Reconverting the MJCF now replaces only the base file, and your edits are applied on top of it. If the MJCF renames
or removes a prim you edited, the edit no longer applies to anything.

Before editing, check whether the change belongs in the config instead. These settings in `LEAP_XELA_CFG` are applied
at spawn time and override whatever the USD says:

- joint stiffness, damping, armature, friction and effort limit (`actuators`)
- gravity and depenetration speed (`rigid_props`)
- self-collision and solver iteration counts (`articulation_props`)

Change those in Python, not in the USD. Use the USD for what the config can't set, such as collision shapes, masses,
joint limits and joint axes.

## Training

Training uses RSL-RL PPO with the Allegro task's settings (`tasks/reorient/config/leap_xela/agents/rsl_rl_ppo_cfg.py`:
`[512, 256, 128]` actor and critic, 24 steps per env, 5000 iterations), except `entropy_coef` 0.001, γ = 0.99 and
`clip_actions` 1.0. See [Differences from the Allegro task](#differences-from-the-allegro-task) for why.

### 1. Smoke test

Run a few iterations first, so problems show up in seconds rather than hours:

```bash
uv run isaaclab train --rl_library rsl_rl --task LeapXelaIsaaclab-Reorient-Leap-Xela --num_envs 64 --max_iterations 5
```

It should print 5 "Learning iteration" blocks and end with `Training time: ...`. Short episodes and a success rate of 0
are expected at this stage, because the untrained policy throws the cube.

### 2. Full run

```bash
uv run isaaclab train --rl_library rsl_rl --task LeapXelaIsaaclab-Reorient-Leap-Xela --num_envs 4096
```

- `--num_envs`: the base config uses 8192. Lower it if you run out of GPU memory.
- `--max_iterations N`: overrides the default of 5000.
- `--seed N`: sets the random seed.
- `--run_name NAME`: adds a suffix to the run folder name.
- `presets=randomized`: trains with domain randomisation. Use it for a policy meant for the real hand.
- `--viz newton_gl --max_visible_envs 16`: watches training live. This slows it down.

Each run writes to `logs/rsl_rl/leap_xela_reorient/<date>_<time>[_run_name]/`. A checkpoint `model_<iteration>.pt`
is saved every 50 iterations, and `params/` holds the exact env and agent configs used.

### 3. Monitor progress

```bash
uv run tensorboard --logdir logs/rsl_rl/leap_xela_reorient
```

Then open <http://localhost:6006>. The most useful curves are:

| Curve | What to look for |
|---|---|
| `Metrics/success_rate`, `Metrics/object_pose/consecutive_success` | Should rise. This is the actual goal: goals reached in a row. |
| `Metrics/object_pose/orientation_error` | Should fall below the 0.2 rad success threshold |
| `Episode_Termination/object_out_of_reach` | Should fall as the policy stops dropping the cube |
| `Train/mean_episode_length` | Should grow towards the full 10 s (300 steps) |
| `Policy/mean_std` (action std) | Should slowly shrink from 1.0 |

Add `--logger wandb --log_project_name <project>` to log to Weights & Biases instead.

### 4. Resume a run

```bash
# continue from the newest checkpoint of the newest run
uv run isaaclab train --rl_library rsl_rl --task LeapXelaIsaaclab-Reorient-Leap-Xela --num_envs 4096 --checkpoint latest

# or from a specific file
uv run isaaclab train --rl_library rsl_rl --task LeapXelaIsaaclab-Reorient-Leap-Xela --num_envs 4096 \
    --checkpoint logs/rsl_rl/leap_xela_reorient/<run>/model_1000.pt
```

The weights and optimizer state are restored and the iteration counter continues from the checkpoint, but
`--max_iterations` counts *additional* iterations: to finish a 5000-iteration run from `model_1650.pt`, pass
`--max_iterations 3350`. The resumed run writes to a new log folder.

### 5. Play a trained policy

```bash
uv run isaaclab play --rl_library rsl_rl --task LeapXelaIsaaclab-Reorient-Leap-Xela --num_envs 16 \
    --checkpoint latest --viz newton_gl --real-time
```

`--checkpoint` accepts `latest`, `best` or a path to a `.pt` file. Add `--video --video_length 300` to record a clip
instead of watching live. Play mode uses its own camera (`VISUALIZER_CFG` in `leap_xela_common.py`). It is still a
first guess, so adjust it if the hand is out of frame.

### Presets

Presets are Hydra overrides appended to the command:

| Override | Effect |
|---|---|
| `presets=randomized` | Adds domain randomisation at every reset: hand and cube friction (0.7–1.3 per shape, replacing the fixed 1.0), hand mass (×0.95–1.05), cube mass (×0.4–1.6), joint stiffness (×0.3–3.0) and damping (×0.75–1.5). Restitution is set to 0, the cube's included. The default resets only the cube pose and the finger positions, with friction fixed at 1.0. |
| `physics=newton_mjwarp` | Newton with the MJWarp solver (**default**, the only backend tested) |
| `physics=physx` | PhysX, picking Isaac Sim's PhysX or standalone OV PhysX depending on what is installed |
| `physics=isaacsim_physx` | Isaac Sim PhysX (needs `--extra isaacsim`) |
| `physics=ovphysx` | Standalone OV PhysX (needs `--extra ovphysx`) |

Example: `uv run isaaclab train --rl_library rsl_rl --task LeapXelaIsaaclab-Reorient-Leap-Xela presets=randomized`.

## Success Guided Sampling (SGS)

SGS is from *A Balanced Data Diet: Addressing the Exploration Bottleneck in Mega-Scale RL for Robot Control*
(Zhang, Guaman Castro, Yin et al., CoRL 2026, [arXiv:2610.12465](https://arxiv.org/abs/2610.12465)). It changes
**which tasks the policy practises**, not how they are scored. The policy learns most from tasks it solves about
half the time, so SGS draws those most often.

A *task configuration* here is a pair: the cube's start orientation and its first goal orientation. A fixed **bank**
of 8192 configurations is built once, in three equal families:

| Family | Start | First goal |
|---|---|---|
| `near_goal` | an orientation the cube rests in on a still hand | 0.3–0.8 rad away from the start (easy) |
| `stable` | an orientation the cube rests in on a still hand | anywhere |
| `uniform` | anywhere (the cube may roll off) | anywhere: the original task |

At every episode reset, the SGS command records whether the finished episode reached its first goal, and draws the
next configuration for that env from those success rates. Everything else is the base task: observations, actions,
**rewards**, terminations and physics. Goals after the first one are drawn uniformly, as in the base task. The code
is in `tasks/reorient/sgs/` (`bank.py`, `sampler.py`, `command.py`) and `config/leap_xela/sgs_env_cfg.py`.

### 1. Build the bank (once)

```bash
CUDA_VISIBLE_DEVICES=1 uv run python scripts/sgs/make_bank.py
```

This takes about a minute. It drops 16384 cubes onto a hand held at home, keeps the orientations they come to rest
in, drops those again, and keeps the ones that stay put. It writes three files to
`src/leap_xela_isaaclab/assets/data/sgs/`:

- `bank.pt`: the training bank, 8192 configurations, a third per family
- `eval_bank.pt`: 1024 uniform-only configurations (the original task) from another seed, for evaluation
- `still_hand.pt`: the raw drop results

Expect about 62 % of the first drops and about 87 % of the second drops to settle. Without a bank, the SGS tasks stop
at startup with `SGS bank not found ... Build it once with: uv run python scripts/sgs/make_bank.py`.

**Rebuild the bank whenever the physics changes** (friction, cube size or rest offset, the hand's home pose): which
starts count as "stable" depends on it, and an old bank keeps being used without a warning. Options:
`--num_configs` (32768 is the paper's size), `--near_goal_angle LO HI`, `--seed`.

### 2. Smoke test

```bash
CUDA_VISIBLE_DEVICES=1 uv run isaaclab train --rl_library rsl_rl --task LeapXelaIsaaclab-Reorient-Leap-Xela-SGS \
    --num_envs 256 --max_iterations 5 --viz none
```

The startup printout should show `object_pose | SGSReorientCommand`, and each iteration should log `SGS/...` values.

### 3. Train

Run the base task, the bank sampled uniformly and SGS with the same seed and env count, so the only difference is
how configurations are sampled:

```bash
# one GPU each
CUDA_VISIBLE_DEVICES=0 uv run isaaclab train --rl_library rsl_rl --task LeapXelaIsaaclab-Reorient-Leap-Xela-SGS-BankUniform --num_envs 8192 --viz none --seed 0
CUDA_VISIBLE_DEVICES=1 uv run isaaclab train --rl_library rsl_rl --task LeapXelaIsaaclab-Reorient-Leap-Xela-SGS             --num_envs 8192 --viz none --seed 0

# or both GPUs for one run: --num_envs is PER GPU (8192 each = 16384 in total)
uv run isaaclab train_multigpu --num_gpus 2 --task LeapXelaIsaaclab-Reorient-Leap-Xela-SGS --num_envs 8192 --viz none --seed 0
```

Runs write to `logs/rsl_rl/leap_xela_reorient_sgs/` and `logs/rsl_rl/leap_xela_reorient_bank_uniform/`. With
several GPUs, each GPU process keeps its own success statistics and draws its own configurations; they are not shared
between GPUs.

### 4. Monitor

```bash
uv run tensorboard --logdir logs/rsl_rl
```

| Curve | Meaning |
|---|---|
| `SGS/success_<family>` | Share of recently finished episodes of that family that reached their first goal |
| `SGS/mass_<family>` | The sampler's total probability for that family. ⅓ each at the start; SGS moves mass towards the family nearest a 50 % success rate |
| `SGS/share_<family>` | What this step's resets actually drew. Noisy, because few envs reset per step |
| `SGS/configs_tried` | Fraction of the bank played at least once |
| `SGS/p_mean_tried` | Mean success rate over the configurations tried so far |

**Don't compare runs by their training reward or `Metrics/success_rate`.** Each run trains on a different mix of
tasks, and SGS plays more of the easy `near_goal` family, so its training numbers look better whether or not the
policy is.

### 5. Evaluate

Score every run on the same thing: `eval_bank.pt`, fresh uniform starts and goals (the original task), deterministic
policy.

```bash
uv run python scripts/sgs/evaluate.py --checkpoint logs/rsl_rl/leap_xela_reorient_sgs/<run>/model_4999.pt
uv run python scripts/sgs/evaluate.py --checkpoint logs/rsl_rl/leap_xela_reorient/<run>/model_4999.pt   # base task, for comparison
```

It prints JSON with `first_goal_success` (share of episodes that reach their first goal: SGS's own success signal) and
`goals_per_episode` (what the task's reward keeps asking for). Compare runs by these. Options: `--num_envs`
(default 1024), `--episodes_per_env` (default 3), `--device`, `--presets randomized`.

## Syringe task

The hand holds a syringe in its palm. The index, middle and ring fingers grip the housing, then the thumb pushes
the plunger in. Training uses PPO with the reorient task's network sizes, for 300 iterations (about 15 minutes on
one RTX 4090). Two notes in the task folder explain the design choices and the measurements behind them:

- `tasks/syringe/reward_design.md`: why the `Gated` reward (each stage pays only once the stage before it holds)
  makes the hand grip first and push second.
- `tasks/syringe/domain_randomization.md`: what is randomized, and how policies trained with and without it compare.

| Task id | What it is |
|---|---|
| `LeapXelaIsaaclab-Syringe-Leap-Xela` | The base task. Logs to `logs/rsl_rl/leap_xela_syringe/` |
| `LeapXelaIsaaclab-Syringe-Leap-Xela-Design-<variant>` | The reward-design variants `Control`, `Gated`, `GatedHousing` and `Curriculum`. Logs to `logs/rsl_rl/leap_xela_syringe_design/` |
| `LeapXelaIsaaclab-Syringe-Leap-Xela-Distill-Joints` | A student that sees only the joints, distilled from a `Gated` teacher |
| `LeapXelaIsaaclab-Syringe-Leap-Xela-Distill-Depth` | A student that also sees a depth camera above the palm. Students log to `logs/rsl_rl/leap_xela_syringe_distill/` |

### Domain randomization is on by default

Every episode gets a different syringe (friction, mass, plunger resistance), a different hand (link masses, joint
stiffness, damping, friction), a palm tilted by up to 1.5°, motor commands up to one step late, and noisy joint
readings. `presets=fixed` turns all of it off:

```bash
uv run isaaclab train ... presets=fixed
uv run python scripts/syringe/evaluate.py --checkpoint <run>/model_299.pt --presets fixed
```

### 1. Train the teacher

```bash
CUDA_VISIBLE_DEVICES=1 uv run isaaclab train --rl_library rsl_rl --task LeapXelaIsaaclab-Syringe-Leap-Xela-Design-Gated \
    --num_envs 4096 --viz none --seed 1 --run_name Gated_DR_seed1
```

The `Curriculum` variant starts half its episodes with the housing already gripped. Build those starts once first
with `uv run python scripts/syringe/make_gripped_starts.py` (about a minute).

### 2. Score a policy

Score policies with `evaluate.py`, not by their reward: the reward can be earned while doing the task wrong, for
example by pushing with the wrong finger.

```bash
CUDA_VISIBLE_DEVICES=1 uv run python scripts/syringe/evaluate.py --task LeapXelaIsaaclab-Syringe-Leap-Xela-Design-Gated \
    --checkpoint logs/rsl_rl/leap_xela_syringe_design/<run>/model_299.pt
```

It plays one episode per env (1024 by default) without exploration noise and prints JSON. The main numbers are
`success_rate` (plunger in, housing gripped at the end), `dropped_rate`, `thumb_tip_share` (whether the thumb did the
pushing) and `plunger_in_before_grip_mm` (whether it gripped first). The docstring at the top of the script lists
them all. Options: `--num_envs`, `--device`, `--presets fixed`, and `--plunger_damping` to test a stiffer plunger
(it needs `--presets fixed`, because domain randomization draws its own plunger resistance).

### 3. Distill the teacher into a student

The teacher sees things the real hand cannot measure, such as the syringe's exact pose and the plunger's position.
A student learns to copy the teacher's actions from what the real hand does have: its joint readings, and
optionally a depth camera above the palm. Distillation uses RSL-RL's `Distillation` algorithm (DAgger): the student
drives the hand, and the teacher labels every step with the action it would have taken.

```bash
TEACHER=logs/rsl_rl/leap_xela_syringe_design/<Gated_DR run>/model_299.pt

# joints only: a GRU, so it can remember what it has felt (about 10 minutes)
CUDA_VISIBLE_DEVICES=1 uv run isaaclab train --rl_library rsl_rl \
    --task LeapXelaIsaaclab-Syringe-Leap-Xela-Distill-Joints --num_envs 2048 --checkpoint $TEACHER

# joints and the palm camera: a CNN over the last 3 depth frames (slower: it renders a camera per env)
CUDA_VISIBLE_DEVICES=1 uv run isaaclab train --rl_library rsl_rl \
    --task LeapXelaIsaaclab-Syringe-Leap-Xela-Distill-Depth --num_envs 2048 --checkpoint $TEACHER

# score a student: give the task it was trained on, so the env has its observations (and the camera)
CUDA_VISIBLE_DEVICES=1 uv run python scripts/syringe/evaluate.py \
    --task LeapXelaIsaaclab-Syringe-Leap-Xela-Distill-Depth \
    --checkpoint logs/rsl_rl/leap_xela_syringe_distill/<run>/model_299.pt
```

Here `--checkpoint` is the **teacher**: a PPO checkpoint loads only the teacher, and the student starts from scratch.
The curve to watch is `Loss/behavior`, the mean squared difference between student and teacher actions. It should
fall from about 0.8 to a few hundredths. A first value near 18 means the teacher is not clipped: its raw actions go
past ±1, which the env clips but the loss does not (see `agents/clipped_teacher.py`).

Measured under domain randomization, 1024 episodes each, 300 iterations:

| Policy | Success |
|---|---|
| Teacher (`Gated`) | 99.7% |
| Joints-only student | 97.9% |
| Depth student | 99.6% |
| Depth student, camera blacked out | 68% in one run, 97.6% in another |

A good score does not prove the depth student uses its camera. The start is regular enough that a blind motion
nearly works, and the blacked-out result changed from run to run. Black out the camera
(`evaluate(..., observation_filter=...)` in `evaluate.py`) to check.

To watch a student and see what it sees, play it with the Newton viewer:

```bash
uv run isaaclab play --rl_library rsl_rl --task LeapXelaIsaaclab-Syringe-Leap-Xela-Distill-Depth --num_envs 16 \
    --viz newton_gl --checkpoint logs/rsl_rl/leap_xela_syringe_distill/<run>/model_299.pt
```

A window **What the student sees** opens at the right. For the env picked with its slider, it shows the student's
observations as the policy gets them, noise included: the stacked palm-camera depth frames (depth student only),
and each joint's position and speed readings and last action. The code is in `tasks/syringe/robot_view.py`; the
distillation tasks use the env class in `tasks/syringe/distill_env.py`, which feeds it.

## Project layout

```text
leapXELA_model/                      MuJoCo model of the hand (separate repo, source for the USD)
scripts/assets/
  mjcf_to_usd.py                     MJCF -> USD conversion, plus a Newton viewer to check the result
  make_cube_usd.py                   Writes the cube and goal-cube USDs
scripts/sgs/
  make_bank.py                       Builds the SGS bank and the eval bank (needs a running sim)
  evaluate.py                        Scores a checkpoint on eval_bank.pt
scripts/syringe/
  evaluate.py                        Scores a syringe policy or student on what the task asks for
  make_gripped_starts.py             Builds the gripped starts for the Curriculum variant
src/leap_xela_isaaclab/
  assets/
    leap_xela.py                     LEAP_XELA_CFG: articulation, PD gains, home pose, fingertip bodies
    cube.py                          CUBE_CFG (dynamic cube) and GOAL_MARKER_CFG (visual-only goal cube)
    data/
      leap_xela/leapXELA.usda        Hand USD (from mjcf_to_usd.py)
      cube/{cube,goal_cube}.usda     Cube USDs (from make_cube_usd.py)
      joint_and_actuator.json        Joint/actuator properties read from the MJCF
      sgs/{bank,eval_bank}.pt        SGS banks (from scripts/sgs/make_bank.py)
  tasks/reorient/config/leap_xela/
    __init__.py                      Gym registration
    env_cfg.py                       LeapXelaReorientEnvCfg: scene, events, physics presets
    sgs_env_cfg.py                   The SGS variants: the base task with the SGS command
    leap_xela_common.py              Task-specific robot/cube configs and hand-specific numbers
    agents/rsl_rl_ppo_cfg.py         PPO settings
  tasks/reorient/sgs/
    bank.py                          TaskBank, make_bank, measure_still_hand
    sampler.py                       The SGS sampler (per-configuration success history -> probabilities)
    command.py                       SGSReorientCommand: records outcomes and draws configurations at reset
  tasks/syringe/config/leap_xela/
    env_cfg.py                       LeapXelaSyringeEnvCfg, with the fixed and randomized presets
    reward_design_env_cfg.py         The reward-design variants (Gated, Curriculum, ...)
    distill_env_cfg.py               The students' observations and the palm camera
    agents/rsl_rl_distillation_cfg.py  Teacher and student networks for distillation
    agents/clipped_teacher.py        The PPO actor with its actions clipped to [-1, 1]
  tasks/syringe/mdp/                 The syringe task's actions, events, observations, rewards and terminations
  tasks/syringe/distill_env.py       Env class of the distillation tasks: NaN-safe, plus the student-view panel
  tasks/syringe/robot_view.py        "What the student sees" window in the Newton viewer
tests/test_registration.py           Checks the gym registration
```

`tasks/reorient/mdp/` contains unused template stubs. The task uses the core `isaaclab_tasks.core.reorient.mdp` terms.

## Regenerating the assets

```bash
uv run python scripts/assets/mjcf_to_usd.py            # convert, then open the viewer
uv run python scripts/assets/mjcf_to_usd.py --no-view  # convert only
uv run python scripts/assets/make_cube_usd.py          # cube + goal cube
```

`mjcf_to_usd.py` converts `leapXELA_model/leapXela_generated_mjx_CoACD.xml` as-is. The palm therefore keeps its
original offset from the asset origin. This is fine for this task, because resets only rewrite joint positions and
never the hand's root pose. It would matter for an event that resets the hand's root pose.

## How the hand maps from MuJoCo

All 16 joints share one implicit PD actuator group with the MJCF values:

| MJCF | Isaac Lab | Value |
|---|---|---|
| `<position kp>` | `stiffness` | 3.0 N·m/rad |
| `<joint damping>` | `damping` | 0.2 N·m·s/rad |
| `<joint armature>` | `armature` | 0.00149376 kg·m² |
| `<joint frictionloss>` | `friction` | 0.02 N·m |
| `actuatorfrcrange` | `joint_effort_limit` | 0.2196 N·m |

These values are read from `joint_and_actuator.json`. `get_joint_and_actuator_prop(mujoco=True)` reads them straight
from the MJCF instead and gives the same numbers.

The joint order is fixed (`joint_ordering=JOINT_NAMES`), so actions and observations line up on every backend:
`if_*`, `mf_*`, `rf_*`, then `th_*`.

## Differences from the Allegro task

Everything in the MDP is Allegro's except these settings in `leap_xela_common.py`, `env_cfg.py`,
`agents/rsl_rl_ppo_cfg.py` and `tasks/reorient/env.py`:

| Setting | Allegro | LEAP-XELA | Why |
|---|---|---|---|
| Hand height | 0.5 m | 0.25 m (`FLOOR_Z_OFFSET`) | The MJCF scene's floor was at −0.25 m |
| Goal position = cube spawn + | (0, 0, −0.04) | (0.01, 0, −0.02) (`CUBE_REST_OFFSET`) | Where the cube comes to rest in the LEAP palm |
| `object_out_of_reach` threshold | 0.24 m | 0.12 m | With the goal only 0.28 m up, a cube on the floor would sit right at 0.24 m |
| Hand-link gravity | off | off (same as Allegro) | The weak sim PD gains (kp=3) would otherwise sag; the real hand's servos hold their targets |
| MJWarp `njmax` | 80 | 250 | LEAP requested up to 190 constraint rows; at 120 MJWarp overflowed and silently dropped contacts |
| Reset `joint_position_noise` | 0.2 | 0.05 | A fraction of each joint's range, not radians. LEAP's ~133° finger ranges made 0.2 curl the fingers into the spawning cube and launch it (cube > 1 m/s in 25.6% of resets, vs 2.9% at 0.05) |
| Contact friction (hand and cube) | asset values | 1.0, set once at startup (`robot_friction`, `object_friction` events) | The MJCF gives the hand links 0.2, the fingertip pads 0.5 and the cube 0.3. With those, rotations slip and the policy only learns to hold the cube (goals per episode at iteration 2000: 0.03–0.14, orientation error stuck at ~1.65 rad). With 1.0: 0.26 / 0.22 over 2 seeds, learning from iteration ~500; Allegro gets 0.115 / 0.087. Is 1.0 right for the real fingertips? Not yet checked |
| PPO `entropy_coef` | 0.002 | 0.001 | At 0.002 the action std ran away (1.0 → 2.8 by iteration 2000, 3.9 by 4000); at 0 it collapsed to 0.2 and learning stopped. At 0.001 it stayed between 0.8 and 1.3 in all 8 runs |
| PPO `gamma` | 0.998 | 0.99 | Best mean over 3 seeds (0.073 vs 0.055 goals per episode at iteration 2000, at the old friction). It is also what Isaac Lab's Direct Allegro config uses |
| PPO `clip_actions` | none | 1.0 | Keeps the raw actions that feed the `last_action` obs and the `action_l2` penalty bounded |
| `non_finite_state` termination | none | on, as a time-out | MJWarp very rarely blows up one env (NaN state; once per few hundred million steps). The env's episode ends, its reward for that step is 0 (`NanSafeRewardManager`), and the run continues instead of RSL-RL stopping on the NaN. Count: `Episode_Termination/non_finite_state` |

**Checked in sim** (16 envs, hand held at the home pose for 3 s): the cube settles within 1.5 cm of the goal on
average (2.6 cm at most) and stays in the palm. The play-mode camera (`VISUALIZER_CFG`) is still a first guess.

## Development

```bash
uv run pytest
uv run pre-commit run --all-files
uv run isaaclab --editor     # write pyrightconfig.json for VS Code (Pylance) or Cursor (basedpyright)
```

If ROS is sourced in your shell, pytest may fail with `ModuleNotFoundError: No module named 'lark'` from a ROS pytest
plugin. Run it with ROS removed from the path: `env -u PYTHONPATH uv run pytest`.

USD files are tracked with Git LFS (see `.gitattributes`). Install Git LFS before adding large binary assets.
