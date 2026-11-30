"""The task-configuration bank: N fixed (start orientation, first goal) pairs in three reset families.

The paper pre-collects 32,768 configurations "balanced across three reset strategies" (OmniReset's
Reaching, Stable Grasp, Near-Goal; App. A.2) and SGS samples from that fixed set. For in-hand
reorientation a configuration is

    tau = (cube start orientation, first goal orientation)

and the three families are the in-hand counterparts of OmniReset's:

    near_goal  a settled start, goal a small rotation away              (OmniReset: Near-Goal)
    stable     a settled start, goal anywhere in SO(3)                  (OmniReset: Stable Grasp)
    uniform    start anywhere (it tumbles, may roll off), goal anywhere  (OmniReset: Reaching)
               = the original task

A *settled* start is an orientation the cube came to rest in after being dropped onto a hand held at
home (``measure_still_hand``): a state the physics actually rests in, like OmniReset's stable grasps.

Everything else stays random per episode, as in the core task: the cube's +-1 cm position noise, the
hand's joint noise, domain randomization, and every goal after the first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

import isaaclab.utils.math as math_utils

FAMILIES = ("near_goal", "stable", "uniform")


@dataclass
class TaskBank:
    start_quat: torch.Tensor # (N, 4) xyzw, world frame (the hand is fixed, so also the hand frame)
    goal_quat: torch.Tensor # (N, 4) xyzw
    family: torch.Tensor  # (N,) long, index into family_names
    family_names: tuple[str, ...] = FAMILIES
    meta:dict = field(default_factory=dict)

    def __len__(self) -> int:
        return self.start_quat.shape[0]

    def to(self, device) ->TaskBank:
        return TaskBank(
            self.start_quat.to(device),
            self.goal_quat.to(device),
            self.family.to(device),
            tuple(self.family_names),
            dict(self.meta)
        )

    def save(self, path:str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "start_quat": self.start_quat.cpu(),
                "goal_quat": self.goal_quat.cpu(),
                "family": self.family.cpu(),
                "family_names":list(self.family_names),
                "meta": self.meta,
            },
            path
        )

    @staticmethod
    def load(path:str | Path, device="cpu") -> TaskBank:
        saved = torch.load(path, map_location=device, weights_only=False)
        return TaskBank(
            saved["start_quat"],
            saved["goal_quat"],
            saved["family"].long(),
            tuple(saved["family_names"]),
            saved.get("meta", {})
        )


def goals_near_starts(start_orientations: torch.Tensor, 
                      angle_range: tuple[float, float], 
                      generator=None
) -> torch.Tensor:
    """Make one goal per ``near_goal`` config: its start orientation turned by a random angle in
    ``angle_range`` [rad] about a random axis.

    ``start_orientations`` is (num_near_goal_configs, 4): the cube's start orientation for each
    ``near_goal`` config in the bank, one per row, as an xyzw quaternion. Not per env: the bank is
    built offline, before any env exists. Returns the goal orientations, same shape.

    Used to build ``near_goal`` goals: goal = R * start, a controlled angular distance away. That
    angle is exactly what the success check measures, so setting it directly sets the task's
    difficulty. (Sampling uniform quaternions and keeping the close ones would throw away almost
    every sample.)

    - Axis: a normalised 3D Gaussian, so uniform on the sphere and no rotation direction is favoured.
    - ``R`` is multiplied on the left, so the rotation is in the world frame (= hand frame, since
      the hand is fixed). "0.5 rad about a" means the same thing whatever the start orientation is.
    - The angle is uniform in ``angle_range``. That is *not* the Haar measure restricted to that
      band, which would weight larger angles more (density ~ sin^2(theta/2)). It is fine for an
      easy family, but use inverse-CDF sampling if you need "uniform over all orientations within
      [min_angle, max_angle] of the start".
    """

    num_near_goal_configs = start_orientations.shape[0]
    device = start_orientations.device
    axis = torch.randn(
        num_near_goal_configs, 3,
        device = device,
        generator=generator        
    )
    axis = axis / axis.norm(dim=1, keepdim=True)

    min_angle, max_angle = angle_range
    angle = min_angle + (max_angle - min_angle) * torch.rand(num_near_goal_configs, device=device, generator=generator)
    start_to_goal_rotation = math_utils.quat_from_angle_axis(angle, axis)

    return math_utils.quat_mul(start_to_goal_rotation, start_orientations)

def make_bank(
    num_configs:int,
    stable_starts: torch.Tensor,
    shares: dict[str, float] | None = None,
    near_goal_angle: tuple[float, float] = (0.3, 0.8),
    seed: int = 0
)-> TaskBank:
    """Build a bank whose families have the given shares (default: equal thirds, the paper's balance).
    
    Args:
        num_configs: how many configurations the bank holds, in total over all three families. One
            configuration = one (cube start orientation, first goal orientation) pair, i.e. one row
            of the bank. At each episode reset, SGS picks one row for that env. Independent of
            num_envs: many envs can draw the same row. ``scripts/sgs/make_bank.py`` uses 8192 by
            default; the paper uses 32768.
        stable_starts: (num_stable_starts, 4) xyzw orientations the cube came to rest in when dropped
            on a still hand (``measure_still_hand``). The stable and near_goal starts are drawn from these.
        shares: fraction of the bank per family; must cover ``FAMILIES`` and sum to 1.
        near_goal_angle: rotation between start and goal for ``near_goal`` [rad]. Its lower end must be
            above the success threshold (0.2 rad), or the goal would count as reached at once.
        seed: for reproducibility.
    """
    shares = shares or {family:1.0 / len(FAMILIES) for family in FAMILIES}
    if set(shares) != set(FAMILIES):
        raise ValueError(f"shares must have exactly one entry per family {FAMILIES}, got keys {sorted(shares)}")
    if abs(sum(shares.values()) - 1.0) > 1e-6:
        raise ValueError(f"shares must sum to 1 (they are fractions of the bank), got {sum(shares.values())}: {shares}")

    rng = torch.Generator(device="cpu").manual_seed(seed)
    family_sizes = [int(round(shares[family] * num_configs)) for family in FAMILIES]
    family_sizes[-1] = num_configs - sum(family_sizes[:-1])  # absorb rounding so the sizes sum to num_configs
    
    stable_starts = stable_starts.cpu()

    def pick_stable_starts(count):
        return stable_starts[torch.randint(len(stable_starts), (count,), generator=rng)]

    def random_quats(count):
        """``count`` completely random orientations (xyzw quaternions), every orientation equally likely.

        Draw 4 random numbers, each on its own, from the standard normal (Gaussian, bell-curve)
        distribution: mean 0, standard deviation 1, which is what ``torch.randn`` gives. Then scale the
        4-vector to length 1. Four such numbers together form a cloud that looks the same in every direction, so every unit 4-vector, i.e. every quaternion, i.e. every
        rotation, is equally likely. (Three random Euler angles would NOT be: they bunch up near some
        orientations, like random latitude/longitude bunches points at the poles.)
        """
        quats = torch.randn(count, 4, generator=rng)  # randn = normal (Gaussian), NOT rand (uniform in [0, 1))
        return quats / quats.norm(dim=1, keepdim=True)

    starts, goals, family_ids = [], [], []
    for family_idx, (family_name, family_size) in enumerate(zip(FAMILIES, family_sizes)):
        
        if family_name == "near_goal":
            start = pick_stable_starts(family_size)
            goal = goals_near_starts(start, near_goal_angle, generator=rng)
        elif family_name == "stable":
            start, goal = pick_stable_starts(family_size), random_quats(family_size)
        else:  # uniform
            start, goal = random_quats(family_size), random_quats(family_size)
        
        starts.append(start)
        goals.append(goal)
        family_ids.append(torch.full((family_size,), family_idx, dtype=torch.long))
    
    meta = {"shares": shares, "near_goal_angle": near_goal_angle, "seed": seed, "num_stable_starts": len(stable_starts)}
    return TaskBank(torch.cat(starts), torch.cat(goals), torch.cat(family_ids), FAMILIES, meta)

def hold_still_action(env) -> torch.Tensor:
    """The action that holds every finger at its default joint position.

    The action term maps a in [-1, 1] linearly onto each joint's soft limits, so a = 0 is the middle of
    the range, not the home pose (Lesson 10). Invert that map for the default joint positions.
    """
    action_term = env.action_manager.get_term("joint_pos")
    robot = env.scene["robot"]

    joint_ids = action_term._joint_ids
    limits = robot.data.soft_joint_pos_limits.torch[:, joint_ids]
    
    default_pos = robot.data.default_joint_pos.torch[:, joint_ids]
    lower, upper = limits[..., 0], limits[..., 1]
    
    return (2.0 * (default_pos - lower) / (upper - lower) - 1.0).clamp(-1.0, 1.0)

@torch.no_grad()
def measure_still_hand(
    env,
    start_orientations: torch.Tensor,
    seconds: float = 1.0,
    max_dist: float = 0.03,
    max_speed: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Drop the cube onto a hand that holds still, once per start orientation, and see where it comes to rest.

    What happens, in order:
      1. The sim runs ``env.num_envs`` cubes at once, so the start orientations are tested in batches of
         that size.
      2. For each batch: reset every env and turn each cube to its start orientation (``_place_cubes``).
      3. Hold every finger at its home pose for ``seconds`` and note which cubes fell off
         (``_hold_hand_still``).
      4. Read where each cube ended up and decide whether it *settled*: it never fell off, it is within
         ``max_dist`` [m] of the goal position, and it moves slower than ``max_speed`` [m/s]
         (``_measure_where_cubes_ended``).

    Args:
        env: the reorient env (any ``num_envs``).
        start_orientations: (num_starts, 4) xyzw quaternions, the cube orientations to drop from.
        seconds: how long the hand holds still before measuring [s].
        max_dist: furthest a settled cube may be from the goal position [m].
        max_speed: fastest a settled cube may still be moving [m/s].

    Returns:
        A dict of tensors on the CPU, one entry per start orientation, in the order given:
            settled      (num_starts,) bool
            final_quat   (num_starts, 4) xyzw orientation the cube ended in. Only meaningful where ``settled``.
            turned       (num_starts,) angle between the start and the final orientation [rad]
            dist         (num_starts,) distance from the goal position at the end [m]
    """
    num_steps = int(round(seconds / env.step_dt))
    results = {"settled": [], "final_quat": [], "turned": [], "dist": []}

    for batch_start in range(0, len(start_orientations), env.num_envs):
        batch_orientations = start_orientations[batch_start:batch_start + env.num_envs].to(env.device)

        _place_cubes(env, batch_orientations)
        episode_ended = _hold_hand_still(env, num_steps)
        batch_results = _measure_where_cubes_ended(env, batch_orientations, episode_ended, max_dist, max_speed)

        for name, values in batch_results.items():
            results[name].append(values)

    # Join the batches back into one entry per start orientation.
    return {name: torch.cat(values_per_batch) for name, values_per_batch in results.items()}


def _place_cubes(env, orientations: torch.Tensor) -> None:
    """Reset every env, then turn the first ``len(orientations)`` cubes to the given orientations.

    ``env.reset()`` puts each cube in a random orientation (the task's own reset event), so we overwrite
    the orientation afterwards. The position from the reset is kept: on the hand, with its +-1 cm noise.
    """
    env.reset()
    cube = env.scene["object"]

    # The last batch can be smaller than num_envs. Only touch the envs this batch uses; the spare envs
    # keep their random reset and are never read.
    num_cubes = orientations.shape[0]
    env_ids = torch.arange(num_cubes, device=env.device)

    # Build the new pose: same position, new orientation. A root pose is (x, y, z, qx, qy, qz, qw).
    # Copy first: root_pose_w is a view into the sim's own state buffer, and we must not edit that in place.
    pose = cube.data.root_pose_w.torch[:num_cubes].clone()
    pose[:, 3:7] = orientations
    cube.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)


def _hold_hand_still(env, num_steps: int) -> torch.Tensor:
    """Hold every finger at its home pose for ``num_steps`` env steps. Return which episodes ended meanwhile.

    Returns:
        (num_envs,) bool, True where the env's episode ended at some step, e.g. because the cube fell off.

    Why the caller needs this: when an episode ends, the env resets itself immediately, inside
    ``env.step()``, and puts a fresh cube on the hand. At the end of the loop that env shows the fresh cube,
    not where the dropped one went. Without this flag, a cube that fell off could look like one that
    settled perfectly.
    """
    hold_action = hold_still_action(env)  # the home joint positions, as an action; the same every step
    episode_ended = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    for _ in range(num_steps):
        env.step(hold_action)
        # reset_buf only marks the envs that ended on *this* step, so keep a running OR over all steps.
        episode_ended |= env.reset_buf

    return episode_ended


def _measure_where_cubes_ended(
    env,
    start_orientations: torch.Tensor,
    episode_ended: torch.Tensor,
    max_dist: float,
    max_speed: float,
) -> dict[str, torch.Tensor]:
    """Read where each cube of this batch ended up and decide whether it settled. See ``measure_still_hand``."""
    cube = env.scene["object"]
    command = env.command_manager.get_term("object_pose")

    # Only read the envs this batch used (the last batch can be smaller than num_envs).
    num_cubes = start_orientations.shape[0]

    # Where each cube is now, and how far that is from the task's goal position.
    # Copy the orientation: root_quat_w is a view into the sim's state buffer, which the next batch's
    # reset and steps overwrite. (.cpu() below would copy too, but not if the env itself runs on the CPU.)
    final_orientation = cube.data.root_quat_w.torch[:num_cubes].clone()
    cube_pos = cube.data.root_pos_w.torch[:num_cubes]
    goal_pos = command.pos_command_w[:num_cubes]
    dist_to_goal = torch.linalg.norm(cube_pos - goal_pos, dim=1)

    # How fast each cube is still moving. A cube that is still rolling has not settled.
    cube_velocity = cube.data.root_lin_vel_w.torch[:num_cubes]
    cube_speed = torch.linalg.norm(cube_velocity, dim=1)

    # Settled = the episode never ended (the cube never fell off), the cube is near the goal position,
    # and it has stopped moving.
    episode_kept_running = ~episode_ended[:num_cubes]
    settled = episode_kept_running & (dist_to_goal < max_dist) & (cube_speed < max_speed)

    # How far the cube turned while settling: the angle between its start and final orientation.
    turned = math_utils.quat_error_magnitude(final_orientation, start_orientations)

    return {
        "settled": settled.cpu(),
        "final_quat": final_orientation.cpu(),
        "turned": turned.cpu(),
        "dist": dist_to_goal.cpu(),
    }
