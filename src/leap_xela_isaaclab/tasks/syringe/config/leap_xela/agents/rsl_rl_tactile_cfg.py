"""PPO settings for the tactile and blind syringe tasks (Lessons 24-26): an asymmetric actor-critic.

The actor reads the observation group ``policy`` (joints, plus the tactile pads in the Tactile variant): only what
the real hand can measure, because the actor is what will run on it. The critic reads ``critic``, the original
task's full state (syringe pose and speed, plunger extension, contact forces). The critic is thrown away after
training, so it may use anything the simulator knows, and a critic that knows the true state judges the actor's
moves much better than one that has to guess it.
"""

from isaaclab.utils import configclass

from .rsl_rl_ppo_cfg import LeapXelaSyringePPORunnerCfg


@configclass
class LeapXelaSyringeTactilePPORunnerCfg(LeapXelaSyringePPORunnerCfg):
    """The syringe task's PPO, with the actor and the critic fed different observation groups."""

    experiment_name = "leap_xela_syringe_tactile"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
