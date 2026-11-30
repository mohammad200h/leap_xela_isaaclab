# What healthy training looks like

Which curves to watch while `isaaclab train` runs, what each one means, and what good and bad look like
for the LEAP-XELA reorient task.

Open TensorBoard in a second terminal and leave it running:

```bash
cd leap_xela_isaaclab
uv run tensorboard --logdir logs/rsl_rl/leap_xela_reorient
```

The console prints the same numbers every iteration (`Mean action std`, `Metrics/success_rate`, ...).
TensorBoard is easier because it shows the trend.

## The task in one paragraph

Every episode lasts at most **10 s = 300 control steps** (30 Hz). The cube starts in the palm with a random
orientation, and the policy has to turn it to a random **goal orientation**. A goal counts as reached when
the cube is within **0.2 rad (11.5°)** of it. A new random goal is then drawn straight away, so a good policy
reaches several goals per episode. The episode ends early if the cube leaves the palm (`object_out_of_reach`).

## The 6 curves to watch first

| Curve | What it is | Healthy |
|---|---|---|
| `Train/mean_episode_length` | Steps per episode, averaged over the episodes that just ended. Max 300. | Rises fast to 250–300 and stays there. |
| `Episode_Termination/object_out_of_reach` | Fraction of ended episodes in which the cube was lost. | Falls quickly to about 0.1 or lower. |
| `Metrics/object_pose/orientation_error` | Angle [rad] between the cube and its current goal, at the end of the episode. | Keeps falling, **towards and below 0.2**. |
| `Metrics/object_pose/consecutive_success` | Average number of goals reached per episode. | Starts at 0, then climbs **past 1 and keeps rising**. This is the real objective. |
| `Policy/mean_std` | The exploration noise (see below). | Starts at 1.0, then **falls** as the policy improves. |
| `Loss/entropy` | The same thing as `mean_std`, on a log scale (22.7 at std 1.0). | Falls together with `mean_std`. |

If those six look right, the run is healthy. The rest of this page explains each group, then lists the
warning signs.

## Metrics, group by group

### `Metrics/*`: how well the task is done

- **`orientation_error`** [rad]: the angle between the cube and its goal when the episode ends. Two random
  orientations are about 2.1 rad apart on average, which is where a policy that has learned nothing sits.
  Success needs < 0.2.
- **`position_error`** [m]: the distance between the cube and the goal *position* in the palm. It falls to
  about 0.025 m early and then barely changes. That's fine: the task is about orientation, and
  position only needs to stay close.
- **`consecutive_success`**: the goals reached per episode, on average. 0.05 means one episode in 20
  reaches one goal. 3 means a typical episode reaches three goals in a row.
- **`success_rate`**: `goals / (goals + 1)` per episode, averaged. 0 goals gives 0, 1 goal 0.5, 3 goals 0.75,
  9 goals 0.9. It rises with `consecutive_success`, but is squashed below 1.

### `Episode_Termination/*`: why episodes ended

These are fractions of the episodes that ended in that iteration, so they add up to 1.

- **`time_out`**: the episode ran the full 10 s. High is good: the cube stayed in the hand.
- **`object_out_of_reach`**: the cube got more than 0.12 m from the goal position, i.e. it was dropped or
  thrown.
- **`non_finite_state`**: the physics blew up in that env (NaN) and the guard ended the episode. It should
  stay at about **0**: a blow-up happens roughly once in a few hundred million steps.

### `Episode_Reward/*`: what the policy is paid for

Each value is that term's reward summed over the episode, divided by the episode's maximum length in seconds.

| Term | Weight | What it pays for | Healthy |
|---|---|---|---|
| `track_orientation_inv_l2` | +1 | Being close to the goal orientation (`1 / (error + 0.001)`) | Rises |
| `success_bonus` | +250 | Each goal reached | Rises; it moves with `consecutive_success` |
| `track_pos_l2` | −10 | Distance from the goal position | Small and steady (about −0.17) |
| `action_l2` | −0.0002 | Large actions | Tiny (about −0.002); it's only a tie-breaker |

`Train/mean_reward` is the total over all terms. It's useful for spotting a crash, but the `Metrics/*`
curves tell you more.

### `Policy/mean_std` and `Loss/entropy`: exploration

During training the policy doesn't output one action. It outputs a mean action, plus Gaussian noise with
this standard deviation, drawn fresh at every step for each of the 16 joints. Actions are in [-1, 1]
(−1 = lower joint limit, +1 = upper), so **std 1.0 is noise of half a joint's range**. The policy learns the
std. As it gets surer, the std should drop, to somewhere around 0.2–0.5. Precise final alignment of the cube
is only possible once the noise is small.

`Loss/entropy` is the entropy of that noise: 22.7 at std 1.0, about 3.4 at std 0.3. Read it as a log-scale
copy of `mean_std`.

`play` uses the mean action with no noise, so a policy usually looks better in `play` than its training
metrics suggest.

### `Loss/*`: the PPO optimiser

- **`Loss/value`**: how badly the critic predicts returns. High in the first iterations, then it falls and
  levels off (about 0.6–0.8 in earlier runs). Small bumps when the policy finds something new are normal.
- **`Loss/surrogate`**: the PPO policy loss. Small and negative (about −0.01). Its exact value says little;
  just watch for it jumping to large numbers.
- **`Loss/learning_rate`**: set automatically (`schedule="adaptive"`) to keep each update's policy change
  near the target KL of 0.01. It moves between about 1e-4 and 1e-3. If it is pinned at its minimum (1e-5)
  for a long time, the updates are too large and something is unstable.

### `Perf/*`: speed

- **`Perf/total_fps`**: env steps per second, summed over all GPUs. About 88k on one 4090 with 8192 envs, and
  about 180k on two.
- **`Perf/collection_time`**: simulation time per iteration (about 2.1 s on one GPU).
- **`Perf/learning_time`**: PPO update time (about 0.14 s).

A sudden drop in fps usually means something else is using the GPU.

## What a healthy run looks like, in phases

The iteration numbers are rough guides, not targets.

1. **Learning to hold the cube** (first ~100–300 iterations)
   - `mean_episode_length` rises from about 20 to 250–300.
   - `object_out_of_reach` falls to about 0.1.
   - `position_error` falls to about 0.025 m.
   - `Loss/value` drops from its starting peak.
2. **Learning to turn it** (the next ~hundreds to a thousand iterations)
   - `orientation_error` falls steadily from about 2.1 rad.
   - `track_orientation_inv_l2` rises.
   - **`mean_std` starts falling below 1.0.**
3. **Reaching goals** (after that, for the rest of the run)
   - `consecutive_success` passes 1 and keeps climbing.
   - `success_rate` heads towards 0.5 and beyond.
   - `success_bonus` grows.
   - `orientation_error` goes below 0.2.
   - `mean_std` keeps shrinking.

Progress is usually step-like: a curve flattens for a while, then the policy finds a new trick and it moves
again. A long flat stretch in phase 3, with `mean_std` still falling, is normal. A flat stretch with
`mean_std` *not* falling is not.

## Warning signs

| What you see | What it means | What to do |
|---|---|---|
| `mean_std` exactly 1.0 for hundreds of iterations, `Loss/entropy` flat at 22.7 | The std is frozen and the policy can't reduce its noise. This happened with the old `std_range=(1e-6, 1.0)` cap. | Check `distribution_cfg` in `agents/rsl_rl_ppo_cfg.py` has no `std_range` |
| `mean_std` climbing above about 1.5 | The entropy bonus is winning: the policy gets no useful learning signal. The first run went to 2.8 and then crashed. | Check the resets (next row), then lower `entropy_coef` (0.002 → 0.001) |
| `object_out_of_reach` stuck at about 0.4 from the start | The reset launches the cube, so the episodes are too short to learn anything | Check `joint_position_noise` in `env_cfg.py` (should be 0.05) |
| `mean_episode_length` stuck far below 300 | The cube keeps falling out; the policy hasn't learned to hold it | As above; if the resets are fine, look at friction |
| `orientation_error` stuck well above 0.2 while `mean_std` has stopped falling | It can rotate the cube, but not precisely | Try higher friction (hand 0.2–0.5 and cube 0.3, Allegro 1.0) |
| `non_finite_state` above 0 at more than the odd iteration | The physics blows up often, not rarely | Look at the MJWarp solver settings in `leap_xela_common.py` |
| `Loss/value` growing steadily or exploding | The critic is diverging | Stop; check the reward terms for very large values |
| `Train/mean_reward` collapses suddenly | The policy got worse after an update | If it doesn't recover within ~100 iterations, resume from an earlier checkpoint |
| Console prints "solver iterations limit reached" or "nefc overflow" | MJWarp's solver or constraint buffer is at its limit | Increase `iterations` / `njmax` in `leap_xela_common.py` |

## Where the numbers above come from

The example values (episode length about 275, `position_error` about 0.026 m, value loss about 0.7, fps
about 88k) are from the run `2026-11-27_16-18-23`. That run had the std frozen at 1.0, so it shows phases 1
and 2 but never phase 3: `orientation_error` levelled off at 1.15 rad and `consecutive_success` at 0.05.
Don't use its success numbers as a target.

## What controls `mean_std` and `Loss/entropy`

**They are one quantity, not two.** The std is a learnable vector of 16 numbers, one per joint (`std_param`
in `rsl_rl/modules/distribution.py`). It doesn't depend on the observation; only the mean comes from the
MLP. `Policy/mean_std` is the average of the 16 values. The entropy is computed from them:

```
entropy = Σᵢ (1.419 + log σᵢ)        # 22.7 at σ = 1; doubling σ adds 16·log 2 ≈ 11
```

So there is no separate knob for entropy: whatever moves the std moves the entropy.

**Two forces move the std.** Both are in the PPO loss (`rsl_rl/algorithms/ppo.py`):

```
loss = surrogate + value_loss_coef·value_loss − entropy_coef·entropy
```

1. **The surrogate (the reward signal).** It shrinks the std when noise costs return, and lets it grow
   when noise helps.
2. **The entropy bonus.** It always pushes the std up. Each step it adds `entropy_coef / σᵢ` (0.001/σᵢ here; Allegro uses 0.002)
   to the gradient on every σᵢ.

How far each update moves the std depends on the learning rate. With `schedule="adaptive"`,
`desired_kl=0.01` sets that rate, and `max_grad_norm` caps each step.

**The knobs.** All of them are in `agents/rsl_rl_ppo_cfg.py`:

| Knob | Where | Effect |
|---|---|---|
| `entropy_coef` | `algorithm` (0.001; Allegro 0.002) | How hard the std is pushed up. 0 removes the push. |
| `init_std` | `GaussianDistributionCfg` (1.0) | The starting std, so the starting entropy too. |
| `std_type` | `GaussianDistributionCfg` (`"scalar"`) | `"log"` learns log σ, so each step changes the std by a fraction of itself. This is usually steadier. |
| `std_range` | `GaussianDistributionCfg` (1e-6, 1e6) | A hard clamp. Past the limit there's no gradient, so the std stays stuck at the limit (the frozen-at-1.0 run). |
| `desired_kl`, `learning_rate` | `algorithm` | How fast the std, and everything else, moves. |

**Why the std can run away (the 1.0 → 2.8 run).** This is a likely mechanism; it hasn't been measured:

1. With `clip_actions = 1.0`, a sampled action beyond ±1 reaches the env as exactly ±1.
2. Once the std is large, many samples are clipped. A still larger std barely changes what the hand does,
   so the surrogate has little reason to shrink it.
3. The entropy bonus keeps pushing up, and the std drifts.

If you see this:

- Lower `entropy_coef` (this config already went 0.002 → 0.001). Don't go to 0: in the 2026-11-28 sweep the std then
  collapsed to 0.2 and learning stopped.
- Or switch to `std_type="log"`.
- If you want a cap, put it well above where the std normally sits, e.g. `std_range=(1e-3, 1.5)`. Never put
  it at `init_std`: the std would freeze there.

## Judging the loss curves

The key thing about PPO losses: **they don't tell you whether the policy is getting better.** In supervised
learning a falling loss means progress. In PPO the data changes every iteration, because it's collected by
the current policy, so the losses are measured against a moving target. Use them as health checks on the
optimiser; for progress, look at the `Metrics/*` curves.

PPO trains two networks, and there are four `Loss/*` curves.

### `Loss/value`: how well the critic predicts

The critic predicts the **return**: the discounted sum of future rewards from the current state. After each
rollout, PPO compares those predictions with the returns that actually followed. The loss is the mean
squared error between the two.

- **Why it matters:** PPO judges each action by how much better it did than the critic expected. That
  difference is called the advantage. A bad critic gives noisy advantages, and the policy learns slowly.
- **Healthy:**
  - High in the first iterations, while the critic knows nothing and the returns change fast.
  - Then a quick fall, and a level, slightly bumpy plateau. Earlier runs settled at about 0.6–0.8.
  - It doesn't go to 0: the episodes are random (random goals, random starts), so returns can't be
    predicted exactly.
  - Bumps are normal when the policy finds something new, such as starting to reach goals. The returns
    suddenly grow, and the critic needs a few dozen iterations to catch up.
- **Unhealthy:** it climbs steadily or explodes and doesn't come back down. The critic is diverging,
  usually because of reward terms with huge values, or a learning rate that's too high.

### `Loss/surrogate`: the policy loss

This is PPO's objective for the actor: make actions with positive advantage more likely and actions with
negative advantage less likely. It's "clipped": no action's probability may change by more than ±20% per
update (`clip_param=0.2`), so each update stays small and safe.

- **Healthy:** small and slightly negative, about −0.01 to −0.02 (−0.0156 in run `2026-11-27_16-18-23`). It
  hovers near zero by construction, because each update starts from the policy that collected the data.
  **Its exact value means almost nothing.** It doesn't trend down as the policy improves.
- **Unhealthy:** large jumps, say beyond ±0.1, or NaN. That means very large advantages or a broken update.

### `Loss/entropy`: how random the policy is

This is the entropy of the action noise. It's a direct function of the std, summed over the 16 joints. The
value shown is the entropy itself: `entropy_coef` (0.001) times it is a *bonus* that rewards keeping some
randomness, so the policy doesn't stop exploring too early.

- **Reading it:** 22.7 means std 1.0 on every joint, about 3.4 means std 0.3, and 0 means std about 0.24.
- **Healthy:** it falls slowly and steadily, together with `Policy/mean_std`, as the policy gets surer.
- **Unhealthy:**
  - **Perfectly flat at 22.7:** the std is frozen. That was the cap bug, and run `2026-11-27_16-18-23` had
    22.7 at every logged point.
  - **Rising:** the entropy bonus is beating the reward signal. The first run's std went to 2.8.
  - **Crashing towards 0 early:** exploration stopped before the policy had learned anything. It settles
    into a mediocre behaviour.

### `Loss/learning_rate`: set by PPO, not by you

With `schedule="adaptive"`, RSL-RL adjusts the learning rate after each update. If the policy changed more
than the target (`desired_kl=0.01`), the rate drops; if it changed less, the rate rises.

- **Healthy:** it moves around inside a band, in earlier runs between 1.3e-4 and 3e-4. It's often lower
  later in training, when fine changes matter.
- **Unhealthy:** pinned at the minimum (1e-5) for a long time. Every update changes the policy too much
  even with tiny steps, which is a sign of instability.

### Summary

| Curve | Healthy shape | Worry if |
|---|---|---|
| `Loss/value` | high → falls → bumpy plateau, never 0 | grows steadily or explodes |
| `Loss/surrogate` | small, near −0.01, no trend | large jumps or NaN |
| `Loss/entropy` | slow, steady fall alongside `mean_std` | perfectly flat, rising, or crashing early |
| `Loss/learning_rate` | moves within a band | pinned at 1e-5 |

If all four look healthy, the optimiser is fine, and the `Metrics/*` curves show whether the task is
actually being learned. Run `2026-11-27_16-18-23` is the example: its value loss and surrogate looked
healthy, but the flat entropy at 22.7 was the warning sign.
