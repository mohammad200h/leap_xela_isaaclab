"""PPO settings for the syringe task: the reorient task's, with far fewer iterations and its own log folder."""

from isaaclab.utils import configclass

from leap_xela_isaaclab.tasks.reorient.config.leap_xela.agents.rsl_rl_ppo_cfg import LeapXelaReorientPPORunnerCfg


@configclass
class LeapXelaSyringePPORunnerCfg(LeapXelaReorientPPORunnerCfg):
    max_iterations = 300
    experiment_name = "leap_xela_syringe"
