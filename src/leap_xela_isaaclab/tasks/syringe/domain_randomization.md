# Domain randomization for the syringe task

*Branch `syringe-domain-randomization`, experiments run 2026-12-22.*

## Summary

The syringe task now trains under domain randomization (DR) **by default**: every episode gets a different
syringe, a different hand and a slightly tilted palm, the motor commands arrive up to one step late, and the joint
readings are noisy. It works with every task variant. `presets=fixed` turns all of it off, giving the task as it
was before this branch (`presets=randomized` also exists and names the default explicitly).

```bash
# with DR (the default)
uv run isaaclab train --rl_library rsl_rl --task LeapXelaIsaaclab-Syringe-Leap-Xela-Design-Gated \
    --num_envs 4096 --seed 1 --run_name Gated_DR_seed1
uv run python scripts/syringe/evaluate.py --checkpoint <run>/model_299.pt

# without DR
uv run isaaclab train ... presets=fixed
uv run python scripts/syringe/evaluate.py --checkpoint <run>/model_299.pt --presets fixed
```

`evaluate.py --plunger_damping` needs `--presets fixed`, because DR draws its own plunger damping at every reset;
the script refuses the combination otherwise. `scripts/syringe/make_gripped_starts.py` always records on fixed
physics, as the committed bank was.

The runs below were trained while DR was still opt-in (`presets=randomized`), which is the same configuration as
today's default.

| (seed 1 / seed 2, 1024 episodes each) | success, fixed physics | success, randomized | dropped, randomized |
|---|---|---|---|
| Control, trained without DR | 100 / 99.7% | **94.5 / 81%** | 0.4 / 5.5% |
| Gated, trained without DR | 99.9 / 99.9% | **87.6 / 96.3%** | 6.7 / 2.6% |
| Control, trained **with** DR | 100 / 100% | **99.8 / 99.9%** | 0 / 0% |
| Gated, trained **with** DR | 100 / 100% | **99.7 / 99.6%** | 0.1 / 0.1% |

The policies trained without DR fail on up to a fifth of the randomized episodes. Trained with DR, both variants
succeed on randomized physics as often as on fixed physics, in the same 300 iterations and at the same speed
(3.3 s per iteration, two runs per GPU). Gated still grips before it pushes (0.4–1.1 mm of plunger travel before the
grip, against 15–34 mm for Control).

## 1. What is randomized

All values are drawn anew per env at every reset. The ranges, and why each was chosen, are in the "Domain
randomization" section of `config/leap_xela/env_cfg.py`. None was measured on the real hand or syringe.

| what | range | how |
|---|---|---|
| syringe friction (housing and plunger) | 0.5 – 1.2 (sim: 1.0) | `randomize_rigid_body_material` |
| hand friction | fixed at 0.5 (sim: 1.0) | see trap 1 below |
| syringe mass and inertia | × 0.7 – 1.5 | `randomize_rigid_body_mass` |
| plunger damping | 0 – 10 N·s/m | unchanged, `PLUNGER_DAMPING_RANGE` |
| hand link mass and inertia | × 0.6 – 1.8, per link | `randomize_rigid_body_mass`; range from the sysid's fitted multipliers |
| finger PD stiffness | × 0.8 – 1.2 | `randomize_actuator_gains` |
| finger PD damping | × 0.7 – 1.3 | `randomize_actuator_gains` |
| finger dry friction | × 0.5 – 2.0 | new `mdp.randomize_joint_dry_friction`, see trap 2 |
| finger armature | × 0.7 – 1.3 | `randomize_joint_parameters` |
| palm tilt | up to 1.5° about each horizontal axis | per-env gravity (`randomize_physics_scene_gravity`) |
| motor command delay | 0 or 1 control step (0 / 33 ms), per episode | new `mdp.DelayedEMAJointPositionToLimitsActionCfg` |
| joint position noise | ± 0.01 (0.5% of each joint's range) | observation noise |
| joint velocity noise | ± 0.1 rad/s | observation noise |

The privileged observations of the syringe get no noise: a later student policy will estimate them itself.

`scripts/syringe/evaluate.py` gained `--presets`: it scores under DR by default, on fixed physics with
`--presets fixed`.

## 2. Two traps found on the way

**1. MJWarp takes the larger of two frictions.** A contact's friction is the max of the two touching surfaces'
(`mujoco_warp/_src/collision_core.py`). With the hand at 1.0, randomizing the syringe below 1.0 would have changed
nothing. Under DR the hand is set to 0.5, the bottom of the syringe's range, so every hand–syringe contact
gets the syringe's draw.

**2. Isaac Lab's `randomize_joint_parameters` also scales passive damping.** When asked to randomize joint
friction, it also scales each joint's viscous friction by a separate draw from the same range. On this hand that
is the 0.2 of passive damping Newton imports from the USD (the "double damping" of the 2026-12-09 sysid), so a
friction range of 0.5 – 2.0 would have swung the total finger damping from 0.24 to 0.66. The sysid measured the
real hand's damping *lower* than the simulated 0.4. `mdp.randomize_joint_dry_friction` changes the dry friction only.

## 3. Checks

* Every randomized value was read back from the MJWarp model the solver steps (`geom_friction`, `body_mass`,
  actuator gains, `dof_frictionloss`, `dof_armature`, `opt.gravity`). All of them differ across envs and change
  between resets. `presets=fixed` leaves all of them at their fixed values.
* The delayed action term sends exactly this step's smoothed target to lag-0 envs and the previous step's to
  lag-1 envs (largest error 2e-7).

## 4. Which randomization hurts an untrained policy

Gated seed 1, trained without DR, scored with one randomization switched on at a time (1024 episodes each):

| switched on | success | dropped |
|---|---|---|
| none | 99.9% | 0% |
| **palm tilt** | **94.1%** | **3.3%** |
| **syringe friction** | **97.2%** | 0% |
| any other one alone | 99.7 – 100% | ≤ 0.1% |
| all | 88.5% | 4.8% |

The tilt matters most: the syringe is a cylinder lying on the palm, and on a 1.5° slope it starts rolling before
the fingers close. The other terms barely matter on their own but add up.

## 5. Not done

* **Ranges are guesses.** Measure what can be measured on the real setup: the palm's tilt in the rig, the real
  syringe's mass (empty and filled), and the plunger's resistance.
* **No stress test outside the training ranges** (e.g. 3° tilt, friction 0.3).
* **The double damping is not fixed** and the sysid's fitted values are not applied; DR brackets the current
  simulated values, not the measured ones. Fixing the damping would change the default physics, so it is left as
  a separate decision.
* **Observation delay.** Only the commands are delayed. A camera-based student will need its own image delay.
