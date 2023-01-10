from rlkit.core.eval_util import create_stats_ordered_dict
import numpy as np
import copy
from collections import deque, OrderedDict
from functools import partial
import time

def rollout_plus(
		env,
		agent,
		params,
		goal_sample,
		skill_info: dict,

		max_path_length=np.inf,
		render=False,
		render_kwargs=None,
):
	if render_kwargs is None:
		render_kwargs = {}

	observations = []
	actions = []
	rewards = []
	params_list = []
	goals = []

	dones = []
	env_infos = []
	full_states = []
	full_next_states = []
	task_progress = []

	path_length = 0

	state = env.get_full_state() # do not reset env
	# another way to wrap shortcut policy (reach), but not very not good as this only benefit exploration but not execution
	agent.reset("Train") # sample action dist
	# agent.make_deterministic(False)
	# reset agent to ensure the reach action to be executed

	if render:
		env.render(**render_kwargs)

	force_grip_cmd = skill_info.get("force_grip_cmd", None)
	preprocess_fn = partial(skill_info["get_state"], *params)
	reward_fn = partial(skill_info["reward_fn"], *params)
	# check_success = partial(skill_info["check_success"], *params)

	while path_length < max_path_length:
		obs, prep_info = preprocess_fn(state=state,
		                               goal_sample=goal_sample)
		a, prep = agent.get_action(obs, **{"prep_info": prep_info})

		use_delta = not prep
		next_state, task_prog, done, env_info = env.step(copy.deepcopy(a), use_delta)
		r = reward_fn(state=next_state, goal_sample=goal_sample)
		# done = check_success(state=next_state, goal_sample=goal_sample)
		task_progress.append(task_prog)

		if render:
			env.render(**render_kwargs)
		# maybe skip the first k steps for adding to the buffer
		# need to render for verifying

		path_length += 1
		if not prep:
			observations.append(obs)

			# save obs for policy learning
			rewards.append(r)
			dones.append(done)
			actions.append(a)
			goals.append(goal_sample)
			params_list.append(params)

			full_states.append(state)
			full_next_states.append(next_state)
			env_infos.append(env_info)

		if done:
			# should not get here
			# env.reset() # reset to avoid error
			# agent.reset("Train")
			break

		state = next_state

	actions = np.array(actions)
	if len(actions.shape) == 1:
		actions = np.expand_dims(actions, 1)
	observations = np.array(observations)
	rewards = np.array(rewards)
	if len(rewards.shape) == 1:
		rewards = rewards.reshape(-1, 1)
	task_progress = np.array(task_progress)

	return dict(
		observations=observations,
		actions=actions,
		rewards=rewards,
		params_list=params_list,
		goals=goals,
		dones=np.array(dones).reshape(-1, 1),
		env_infos=env_infos,
		full_states=full_states,
		full_next_states=full_next_states,
		task_progress=task_progress
	)


class GoalConditionedPathCollectorPlus(object):
	def __init__(
			self,
			env,
			max_num_epoch_paths_saved=None,
			render=False,
			render_kwargs=None,
	):
		if render_kwargs is None:
			render_kwargs = {}
		self._env = env
		self._max_num_epoch_paths_saved = max_num_epoch_paths_saved
		self._epoch_paths = deque(maxlen=self._max_num_epoch_paths_saved)
		self._render = render
		self._render_kwargs = render_kwargs
		self._rollout_fn = rollout_plus

		self._num_steps_total = 0
		self._num_paths_total = 0
		self._num_env_steps_total = 0

	def collect_new_paths(
			self,
			agent,
			max_path_length,
			params,
			goal_sample,
			skill_info,
	):
		'''
		max_path_length: the max episode for finishing a skill, 200 in our exp
		num_steps: not used
		discard_incomplete_paths: not used
		only collect one path each time
		'''

		paths = []
		path = self._rollout_fn(
			env=self._env,
			agent=agent,
			params=params,
			goal_sample=goal_sample,
			skill_info=skill_info,

			max_path_length=max_path_length,
			render=self._render,
			render_kwargs=self._render_kwargs,
		)
		env_steps = len(path['task_progress'])
		path_len = len(path["actions"])
		paths.append(path)

		self._num_paths_total += 1
		self._num_steps_total += path_len
		self._num_env_steps_total += env_steps
		self._epoch_paths.extend(paths)
		return paths

	def get_epoch_paths(self):
		return self._epoch_paths

	def end_epoch(self, epoch):
		self._epoch_paths = deque(maxlen=self._max_num_epoch_paths_saved)

	def get_snapshot(self):
		# store sim state?
		snapshot = dict(
			_epoch_paths=self._epoch_paths,
			_num_steps_total=self._num_steps_total,
			_num_paths_total=self._num_paths_total,
			_num_env_steps_total=self._num_env_steps_total
		)
		return snapshot

	def restore_from_snapshot(self, ss):
		for key in ss.keys():
			assert hasattr(self, key)
			setattr(self, key, ss[key])

	def get_diagnostics(self):
		path_lens = [len(path['actions']) for path in self._epoch_paths]
		if len(path_lens) == 0:
			path_lens = [0]

		stats = OrderedDict([
			('num steps total', self._num_steps_total),
			('num paths total', self._num_paths_total),
			('num env steps total', self._num_env_steps_total)
		])
		stats.update(create_stats_ordered_dict(
			"path length",
			path_lens,
			always_show_all_stats=True,
		))
		return stats
