import numpy as np
import numpy.random as npr
import torch
from rlkit.core import logger
from .pddl.planning import Planner
from .pddl.data_structures import *
from .utils import export_skill_models
from collections import defaultdict
import gc

class goal_evaluator():
	def __init__(self, num_g, cnt, thresh):
		self.stat = {i: [] for i in range(num_g)}
		self.cnt = cnt
		self.thresh = thresh

	def update(self, g_id, res):
		self.stat[g_id].append(res)
		if len(self.stat[g_id]) > self.cnt:
			self.stat[g_id].pop(0)

	def eval_success(self):
		return all(np.mean(v) > self.thresh and len(v) == self.cnt
		           for v in self.stat.values())

	def get_results(self):
		res = {k: np.mean(v) for k, v in self.stat.items()}
		return res

def evaluate_planner(env, operators, learners, state_preds, seed, args, goal_list,
                     max_steps_per_skill, max_num_tries, num_eval, score_th):
	op2data = defaultdict(list)
	evaluator = goal_evaluator(num_g=len(goal_list),
	                           cnt=num_eval, thresh=score_th)

	for skill_name in learners:
		operator = operators[skill_name]
		learner = learners[skill_name]
		export_skill_models(operator=operator, learner=learner, device=learner.device)
	planner = Planner(oprators=operators.values(),
	                  state_preds=state_preds,
	                  seed=seed, args=args)

	data_stat = dict()
	plan_stat = []

	for ind, goal_i in enumerate(goal_list):
		for r in range(num_eval):
			env.reset()
			cur_state = env.get_full_state()
			# todo maybe remove env reset in future (p1)

			plan: TrainPlanRes = planner.plan_with_simulator(
				simulator=env, init_state=cur_state, goal_spec=goal_i,
				max_steps_per_skill=max_steps_per_skill, max_num_tries=max_num_tries, timeout=5)
			if plan is None:
				print("Planning failed!")
				continue
			plan_stat.append([x.action for x in plan.skeleton])

			if plan.success:
				evaluator.update(ind, True)
			else:
				evaluator.update(ind, False)
				for train_data in plan.data:
					op_name = train_data.op_name
					if op_name in learners:
						op2data[op_name].append(train_data)
						data_cnt = data_stat.get(train_data.skill_name, 0) + 1
						data_stat[train_data.skill_name] = data_cnt

	return op2data, data_stat, plan_stat, evaluator

def skill_learning(env,
                   learners: dict,
                   operators: dict,
                   goal_list: list,
                   num_eval,
                   update_freq,
                   state_preds,
                   max_rounds,
                   score_th,
                   max_num_tries=3,
                   max_steps_per_skill=300,
                   seed=0,
                   args=None):

	total_rounds = 0
	env.reset()

	while True:
		if total_rounds > max_rounds:
			break

		# update models
		if total_rounds % update_freq == 0 or total_rounds == 0:
			op2data, data_stat, plan_stat, evaluator = evaluate_planner(
				env=env, operators=operators, learners=learners,
				state_preds=state_preds, goal_list=goal_list,
				max_steps_per_skill=max_steps_per_skill,
				max_num_tries=max_num_tries, num_eval=num_eval,
				score_th=score_th, seed=seed, args=args)
			logger.record_tabular("Update planner", True)
			logger.record_tabular("Data size", data_stat)
			logger.record_tabular("Goal stat", evaluator.get_results())
			logger.record_tabular("Plans", plan_stat)

		logger.record_tabular("Rounds", total_rounds)

		for op_name in op2data:
			learners[op_name].explore(op2data[op_name])
			learners[op_name].train()

		# get path for each operator, must include reward
		skill_learning_info = dict()
		for op_name in learners:
			exe_steps = learners[op_name].expl_data_collector._num_env_steps_total
			skill_epoches = learners[op_name].epoch
			skill_learning_info[op_name] = {"skill_steps": exe_steps,
			                                "skill_epoches": skill_epoches}
			learners[op_name]._log_stats(skill_epoches)
			learners[op_name]._end_epoch(skill_epoches)

		logger.record_tabular("Total steps", skill_learning_info)

		logger.dump_tabular(with_prefix=False, with_timestamp=False)
		if evaluator.eval_success():
			break
		total_rounds += 1
		gc.collect()

	return operators


def testing(env,
            operators: dict,
            goal_list: list,
            state_preds,
            max_num_tries=3,
            max_steps_per_skill=300,
            seed=0,
            args=None):
	planner = Planner(oprators=operators.values(),
	                  state_preds=state_preds,
	                  seed=seed, args=args)

	results = dict()

	for goal in goal_list:
		env.reset()
		cur_state = env.get_full_state()
		# todo maybe remove env reset in future (p1)
		plan: TrainPlanRes = planner.plan_with_simulator(
			simulator=env, init_state=cur_state, goal_spec=goal,
			max_steps_per_skill=max_steps_per_skill, max_num_tries=max_num_tries, timeout=2)
		results[goal] = plan

	return results


# incremental skill learning, automatic curriculum, TAMP
# use planning to accerlerate exploration, multigoal task