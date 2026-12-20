import argparse
import random
import numpy as np
import numpy.random as npr
import robosuite as suite
import robosuite_task_zoo
from rlkit.core import logger

import torch
from rlkit.launchers.launcher_util import setup_logger
import rlkit.torch.pytorch_util as ptu

from tools.algorithm_impl import skill_learning, testing
from tools.utils import load_model_from_pkl

ptu.set_gpu_mode(torch.cuda.is_available())
print(ptu.device)

parser = argparse.ArgumentParser(description="")
parser.add_argument("--task", type=str, default="")
parser.add_argument("--max_num_tries", type=int, default=1)
parser.add_argument("--max_steps_per_skill", type=int, default=300)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--render", action="store_true", default=False)
parser.add_argument("--view", type=str, default="sideview")
parser.add_argument("--ckpt_path", type=str, default="")


args = parser.parse_args()

# seed global RNGs so env.reset() object placement is reproducible
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)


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

def setup_operators(operators, device):
	for name, op in operators.items():
		if op.trainable:
			pkl_path = f"{args.ckpt_path}/{name}/model_latest.pkl"

			print(f"load model from {pkl_path} ...")
			operators[name] = load_model_from_pkl(operator=op,
			                                      pkl_path=pkl_path,
			                                      device=device)

	return operators

operators = setup_operators(operators, "cpu")

results = testing(env=env, operators=operators, seed=args.seed, args=args,
                  goal_list=goal_list, state_preds=state_predicates,
                  max_num_tries=args.max_num_tries, max_steps_per_skill=args.max_steps_per_skill
                  )


for goal, res in results.items():
	print(goal)
	print()
	print("success: ", res)
	print("plan:")
	[print(op.action) for op in res.skeleton]
	print()