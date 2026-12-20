import argparse
import random
import numpy as np
import os
import os.path as osp
import robosuite as suite
import robosuite_task_zoo
from rlkit.core import logger
from glob import glob
import torch
from rlkit.launchers.launcher_util import setup_logger
import rlkit.torch.pytorch_util as ptu

from tools.algorithm_impl import skill_learning
from tools.skill_learner import SkillLearner

ptu.set_gpu_mode(torch.cuda.is_available())
print("device: ", ptu.device)

parser = argparse.ArgumentParser(description="")
parser.add_argument("--task", type=str, default="StowHammer")
parser.add_argument("--max_rounds", type=int, default=500)
parser.add_argument("--max_num_tries", type=int, default=1)
parser.add_argument("--max_steps_per_skill", type=int, default=300)
parser.add_argument("--batch_size", type=int, default=1024)
parser.add_argument("--num_trains_per_round", type=int, default=1000)
parser.add_argument("--num_expl_steps_per_train_loop", type=int, default=3000)
parser.add_argument("--min_num_steps_before_training", type=int, default=30000)
parser.add_argument("--use_entropy_tuning", action="store_true", default=False)
parser.add_argument("--save_model_freq", type=int, default=10)
parser.add_argument("--save_snapshot_freq", type=int, default=30)
parser.add_argument("--planner_update_freq", type=int, default=10)
parser.add_argument("--num_eval", type=int, default=20)
parser.add_argument("--score_thresh", type=float, default=0.8)
parser.add_argument("--log_dir", type=str, default="./outputs/output_local_debug")
parser.add_argument("--resume_dir", type=str, default=None)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--render", action="store_true", default=False)
parser.add_argument("--view", type=str, default="sideview")
parser.add_argument("--debug", action="store_true")
args = parser.parse_args()

# seed global RNGs so env.reset() object placement is reproducible
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

def setup_debug():
	args.max_rounds = 5
	args.batch_size = 32
	args.num_trains_per_round = 10
	args.num_expl_steps_per_train_loop = 300
	args.min_num_steps_before_training = 600
	args.num_eval = 2
	args.save_model_freq = 2
	args.planner_update_freq = 2

if args.debug:
	print("debug mode!")
	setup_debug()

if args.task == "PegInHole":
	from peg_in_hole_pddl import PegInHoleEnv
	env_name = "PegInHoleEnv"
elif args.task == "StowHammer":
	from stow_hammer_pddl import StowHammerEnv
	env_name = "StowHammerEnv"
elif args.task == "MakeCoffee":
	from make_coffee_pddl import MakeCoffeeEnv
	env_name = "MakeCoffeeEnv"
else:
	raise NotImplementedError

def setup_env():
	options = {}
	options["robots"] = ["Panda"]

	controller_conf = suite.controllers.load_controller_config(default_controller="OSC_POSE",)
	controller_conf["control_delta"] = True
	options["controller_configs"] = controller_conf
	options["env_name"] = env_name

	view_name = args.view
	options["camera_names"] = view_name
	options["render_camera"] = view_name

	env = suite.make(**options,
	                 has_renderer=args.render,
	                 has_offscreen_renderer=False,
	                 ignore_done=True,
	                 use_camera_obs=False,
	                 horizon=1e9,
	                 control_freq=20,
	                 use_object_obs=True,)
	return env

env = setup_env()
operators = env.get_operators()
goal_list = env.get_goal_descriptions()
state_predicates = env.get_state_predicates()

variant = dict(
	sac_trainer_kwargs=dict(
		discount=0.99,
		soft_target_tau=5e-3,
		target_update_period=1,
		policy_lr=3E-4,
		qf_lr=3E-4,
		reward_scale=1,
		use_automatic_entropy_tuning=args.use_entropy_tuning,
	),
	replay_buffer_kwargs=dict(
		max_size=int(1E5),
		fraction_goals_rollout_goals=1.,  # equal to k = 4 in HER paper
	),
	qf_kwargs=dict(
		hidden_sizes=[256, 256],
	),
	policy_kwargs=dict(
		hidden_sizes=[256, 256],
	),
	render=args.render
)

for op_name, op in operators.items():
	skill_info = op._skill_info
	variant[op_name] = dict(action_dim=skill_info["action_dim"],
	                        obs_dim=skill_info["obs_dim"],)


SLURM_JOB_ID = os.environ.get("SLURM_JOB_ID", 0)
PID = os.getpid()
# unique suffix per run (debug runs included) so concurrent runs never share a log dir
args.log_dir = args.log_dir + f"_#{SLURM_JOB_ID}_{PID}"

if args.resume_dir is None:
	args.resume_dir = args.log_dir

log_dir = setup_logger(
	variant=variant,
	log_dir=args.log_dir,
	# snapshot_mode="gap",
	# snapshot_gap=args.save_freq,
)

logger.log(f"SLURM ID: {SLURM_JOB_ID}")
logger.log(str(args))


def get_latest_ckpt(ckpt_list):
	ckpts = sorted(ckpt_list, key=lambda x: int(osp.basename(x).split('.')[0].split('_')[1]))
	return ckpts[-1]

def setup_learners(env, operators, log_dir, variant, device):
	learners = {}
	for op_name, op in operators.items():
		if op.trainable:
			learner = SkillLearner(exploration_env=env,
			                       log_dir=log_dir,
			                       save_snapshot_freq=args.save_snapshot_freq,
			                       save_model_freq=args.save_model_freq,
			                       op_name=op_name,
			                       skill_info=op._skill_info,
			                       variant=variant,
			                       batch_size=args.batch_size,
			                       max_path_length=args.max_steps_per_skill,
			                       num_trains_per_round=args.num_trains_per_round,
			                       min_num_steps_before_training=args.min_num_steps_before_training,
			                       num_expl_steps_per_train_loop=args.num_expl_steps_per_train_loop)

			### restore checkpoint
			snapshot_path = f"{args.resume_dir}/{op_name}/snapshot.pkl"
			if osp.exists(snapshot_path):
				learner.restore(snapshot_path)
			###

			learner.to(device)
			learners[op_name] = learner

	return learners

learners = setup_learners(env=env, operators=operators, log_dir=log_dir,
                          variant=variant, device=ptu.device)

skill_learning(env=env, operators=operators, learners=learners,
               goal_list=goal_list, state_preds=state_predicates,
               max_rounds=args.max_rounds, max_num_tries=args.max_num_tries,
               max_steps_per_skill=args.max_steps_per_skill,
               update_freq=args.planner_update_freq,
               num_eval=args.num_eval, score_th=args.score_thresh,
               seed=args.seed, args=args)