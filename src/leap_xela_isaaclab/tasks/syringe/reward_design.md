# Reward design for the syringe task: grip first, then push

*Branch `syringe_reward_design`, experiments run 2026-12-15.*

## Summary

The syringe task has two steps in a fixed order: the index, middle and ring fingers grip the housing, then the
thumb pushes the plunger in. The task as committed reaches 99.8% success, but by the end of training it
**pushes the plunger 21–30 mm in before the fingers close** (out of a 30–50 mm stroke), and the housing slides at
17–19 mm/s while the plunger goes in. The strong `housing_speed` penalty (−150) does not prevent this.

Two standard fixes for multi-step tasks were tried:

| approach | what it does | result |
|---|---|---|
| **1. Stage-gated rewards** (`Gated`) | each stage pays only once the stage before it holds; the push pays for *progress made while gripping*, once | **Fixes the order**: under 1 mm pushed before the grip, housing 3x stiller while pushing, no `housing_speed` penalty needed. Costs 0.2 s (gripping takes time). |
| **3. Start-state curriculum** (`Curriculum`) | half of all episodes start with the housing already gripped | **Faster, more reliable learning** (97–100% success by iteration 50 on both seeds), but **does not fix the order**: same early push as the current task. |

Recommendation: use the **Gated** reward without `housing_speed`. Before making it the default, check it under
plunger resistance (see [Next steps](#next-steps)).

## 1. The problem

The current reward (`RewardsCfg` in `config/leap_xela/env_cfg.py`) pays:

| term | weight [per s] | gated by grip? |
|---|---|---|
| `fingertips_near_barrel` | 0.5 | no |
| `grip` (share of fingers pressing) | 1.0 | – |
| `thumb_near_pad` | 1.0 | **no** |
| `pushed_while_gripping` (share pushed in × share gripping, **every step**) | 4.0 | yes |
| `success` (plunger in and ≥ 2 fingers gripping, every step) | 5.0 | yes |
| `barrel_moved` | −10 | – |
| `housing_speed` (speed of the housing on the palm) | −150 | – |
| `action_rate` | −0.005 | – |

`pushed_while_gripping` looks gated, but it pays for the plunger's **state**, not for pushing. A policy that pushes
the plunger in with an open hand loses nothing: once the fingers close a moment later, the term pays in full for the
rest of the episode, and `success` starts sooner. Pushing early is therefore *rewarded* (about 0.2 s more of
`success`), and the only thing against it is the `housing_speed` penalty. The optimizer finds the balance: push
early, but slowly enough that the penalty stays small.

## 2. What was tried

All variants live in `config/leap_xela/reward_design_env_cfg.py` and are registered as
`LeapXelaIsaaclab-Syringe-Leap-Xela-Design-<variant>`.

### Control
The task exactly as committed (`LeapXelaSyringeEnvCfg`).

### Gated (approach 1: stage-gated rewards)
Two changes, plus removing `housing_speed`:

1. `thumb_near_pad` → `thumb_near_pad_while_gripping`: the thumb's reach for the pad is multiplied by the share of
   fingers gripping. Stage 2 (find the pad) pays only once stage 1 (grip) holds.
2. `pushed_while_gripping` → `PlungerDepthRecordWhileGripping` (weight 20). Each step, the term compares the
   plunger with the deepest point it has reached so far this episode. Any new depth is paid, **times the share of
   fingers gripping**, and the record moves to the new depth whether or not anything was paid.

The second change is the important one. It pays for **progress, not state**, which has two consequences:
- it pays out at most once per episode (pushing the whole stroke in while gripping is worth 20), so there is
  nothing to farm;
- pushing before the grip **spends the reward for good**: the record has moved, and the thumb cannot pull the
  plunger back out to earn it again. Pushing early gains at most about 2.5 of `success` (15 steps × 5 / 30) and
  loses up to 20.

`success` was already gated and stays as it is.

### GatedHousing
Gated, with `housing_speed` (−150) kept: does the penalty still add anything once the order is right?

### Curriculum (approach 3: start-state curriculum)
The Control reward, but at every reset each env has a 50% chance of starting from a **gripped state**: hand joints,
PD targets, and syringe pose and plunger, all drawn from a bank. The bank was recorded with the course's
hand-written grasp (`scripts/syringe/make_gripped_starts.py`: settle 0.7 s, close the three fingers over 1 s, hold
0.5 s, thumb kept back). It kept 4092 of 4096 attempts, those where at least 2 fingers press the housing and the
syringe never left the palm. Checked: right after reset, 46% of envs grip (expected 50%).

The other half of episodes start as usual, so the grasp is still learned, and all evaluation uses the usual start.

## 3. How to choose a reward

The reward is a means; the decision must rest on **what the policy does**, measured by numbers that do not depend
on the reward. Concretely:

1. **Never compare reward totals across designs.** Each design pays for different things. Here, Gated earns less
   reward than Control and is the better policy.
2. **Write down what "good" means, in order of importance, as task measurements.** For the syringe:
   - must: success rate, drop rate;
   - the behaviour asked for: grip before push (`plunger_in_before_grip_mm`), housing still
     (`housing_speed_while_pushing_mm_s`, `housing_net_slide_mm`), thumb does the pushing (`thumb_tip_share`);
   - nice to have: `time_to_success_s`.
   If the first tier ties (here every variant succeeds about 99.8% of the time), the next tier decides.
3. **Score every variant the same way**: the same evaluation env (ordinary start, no curriculum, no exploration
   noise), enough episodes (1024 here), **at least two seeds**, and **several checkpoints**, not only the last.
   Both points mattered here: one Control seed failed until iteration ~150, and Control looked perfect at
   iteration 100 before it learned to push early.
4. **Look at the trade-offs.** Drop any variant another one beats on every measurement; choose among the rest by
   the priorities from step 2, and name the price paid (here, 0.2 s for gripping first).
5. **Prefer the simpler reward** when results are close: fewer terms and no large penalties leave fewer ways for
   the policy to exploit the reward, and less to retune when conditions change.
6. **Test robustness before committing**: rerun the shortlist under harder conditions (plunger resistance,
   randomization, observation noise). The best variant under training conditions can be the most fragile.
7. **Watch it.** Measurements only catch what you thought to measure. If playing the policy shows something odd,
   add a measurement for it to `scripts/syringe/evaluate.py`.

## 4. Setup

- 4096 envs, 300 PPO iterations (the task's default PPO settings), default physics preset (plunger damping fixed
  at 0.5 N·s/m), seeds 1 and 2. Two runs shared each RTX 4090 (~3 s per iteration, ~15 min per run).
- Logs: `logs/rsl_rl/leap_xela_syringe_design/<date>_<variant>_seed<n>/`.
- Evaluation: `scripts/syringe/evaluate.py` on the **base** task (ordinary start), 1024 episodes, no exploration
  noise, checkpoints 50, 100 and 299.

`evaluate.py` gained two measurements for this study:
- `plunger_in_before_grip_mm`: how far the plunger went in while fewer than 2 fingers held the housing;
- `time_to_success_s`: time until the plunger is first in with the housing gripped, averaged over the episodes
  that got there.

## 5. Results

### Final policies (iteration 299), seed 1 / seed 2

| | success | plunger in before grip [mm] | housing speed while pushing [mm/s] | net slide [mm] | time to success [s] |
|---|---|---|---|---|---|
| Control | 99.8 / 99.4% | **21.2 / 30.4** | 17.3 / 18.8 | 6.2 / 8.6 | 0.88 / 0.89 |
| Curriculum | 99.8 / 99.9% | **27.7 / 27.7** | 15.3 / 13.9 | 6.1 / 6.4 | 0.85 / 0.84 |
| Gated | 99.9 / 99.7% | **0.67 / 0.59** | 6.9 / 5.1 | 6.4 / 6.0 | 1.06 / 1.06 |
| GatedHousing | 99.8 / 99.8% | **0.20 / 0.13** | 2.6 / 2.2 | 14.6 / 10.2 | 1.28 / 1.14 |

In every run: drop rate ≤ 0.1%, 3.0 fingers gripping at the end on average, and the thumb's last link does 100% of
the work on the plunger.

### During training: evaluation at iterations 50 and 100

| | success it 50 | success it 100 | plunger in before grip, it 50 → 100 → 299 [mm] |
|---|---|---|---|
| Control seed 1 | 100% | 100% | 0.1 → 0.1 → 21.2 |
| Control seed 2 | **0%** | **0%** | – → – → 30.4 |
| Curriculum seed 1 | 99.9% | 99.8% | 0.1 → 0.1 → 27.7 |
| Curriculum seed 2 | 97.2% | 99.0% | 0.1 → 11.6 → 27.7 |
| Gated seed 1 | 99.8% | 100% | 29.4 → 0.2 → 0.7 |
| Gated seed 2 | 100% | 99.8% | 43.0 → 1.3 → 0.6 |
| GatedHousing seed 1 | 98.7% | 99.0% | 2.4 → 0.1 → 0.2 |
| GatedHousing seed 2 | 100% | 99.4% | 0.1 → 0.1 → 0.1 |

The share of each training episode spent in success (from TensorBoard, `Episode_Reward/success` ÷ 5) tells the
same story about speed: Gated is at 0.70 by iteration 25, Curriculum 0.19–0.35, Control and GatedHousing 0.00.
Curriculum's training numbers are inflated by its gripped starts; the evaluation above is the fair comparison.

## 6. What the results mean

- **The current reward teaches the wrong order, late.** Control grips first at iterations 50–100 and then learns to
  push early to finish ~0.2 s sooner. `housing_speed` (−150) keeps the net slide small but does not stop the early
  push. Success rate cannot see any of this.
- **Gating teaches the order.** Early push goes from 21–30 mm to under 1 mm, and the housing moves 3x slower while
  pushing, even without `housing_speed`. The net slide matches Control (6 mm). The price is 0.2 s, the time the
  grip takes. Early in training (iteration 50) Gated policies still push first; the order appears by iteration 100.
- **`housing_speed` on top of gating trades one housing measure for another.** GatedHousing pushes most gently
  (2 mm/s) but ends with a larger net slide (10–15 mm) and is the slowest. The cause has **not** been checked. A
  guess: its slower grasp lets the freshly dropped syringe roll on the palm before the fingers catch it (a frozen
  hand lets it roll ~18 mm).
- **The curriculum speeds up learning but does not change what is learned.** Both Curriculum seeds succeed by
  iteration 50; Control seed 2 does not succeed at iteration 100. But Curriculum uses Control's reward, and ends at
  the same early push. Starting gripped makes "push" easy to discover; only the reward can say "not before the
  grip". The two approaches solve different problems, so they can be combined (not yet tried).

## 7. Reproduce

```bash
cd leap_xela_isaaclab

# Gripped-start bank for the Curriculum variant (~1 min)
uv run python scripts/syringe/make_gripped_starts.py

# Train one variant (Control, Gated, GatedHousing or Curriculum)
uv run isaaclab train --rl_library rsl_rl --task LeapXelaIsaaclab-Syringe-Leap-Xela-Design-Gated \
    --num_envs 4096 --viz none --seed 1 --run_name Gated_seed1

# Score a checkpoint (always on the ordinary start)
uv run python scripts/syringe/evaluate.py \
    --checkpoint logs/rsl_rl/leap_xela_syringe_design/<run>/model_299.pt

# Watch it
uv run isaaclab play --rl_library rsl_rl --task LeapXelaIsaaclab-Syringe-Leap-Xela-Design-Gated \
    --num_envs 16 --viz newton_gl --checkpoint logs/rsl_rl/leap_xela_syringe_design/<run>/model_299.pt
```

## Next steps

1. **Robustness** (step 6 of the method): evaluate Gated and Control at `--plunger_damping 50` and `100`, and train
   both with `presets=randomized`.
2. **Gated + Curriculum**: the gated reward with gripped starts, to get the right order *and* reliable early
   learning.
3. **Why GatedHousing slides more**: record the housing's path per episode and compare the drop-and-roll phase
   with the push phase.
4. If Gated holds up, make it the task's default reward and drop `housing_speed`.

## Files

| file | what |
|---|---|
| `config/leap_xela/reward_design_env_cfg.py` | the four variants and their PPO config |
| `config/leap_xela/__init__.py` | registers `...-Design-<variant>` |
| `mdp/rewards.py` | `thumb_near_pad_while_gripping`, `PlungerDepthRecordWhileGripping` |
| `mdp/events.py` | `reset_some_to_gripped_start`, `GRIPPED_START_KEYS` |
| `scripts/syringe/make_gripped_starts.py` | builds `assets/data/syringe/gripped_starts.pt` |
| `scripts/syringe/evaluate.py` | `PushOrder`: `plunger_in_before_grip_mm`, `time_to_success_s` |
