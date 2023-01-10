from rlkit.data_management.obs_dict_replay_buffer import Dict, Discrete, \
	flatten_dict, flatten_n
import numpy as np
from functools import partial
from .pddl.data_structures import SampElem

class ObsDictRelabelingBufferPlus(object):
	def __init__(self,
	             max_size,
				 action_dim,
	             fraction_goals_rollout_goals=1.0,
	             ):
		self._action_dim = action_dim
		assert 0 <= fraction_goals_rollout_goals <= 1

		self.max_size = max_size
		self.fraction_goals_rollout_goals = fraction_goals_rollout_goals

		self._actions = np.zeros((max_size, self._action_dim))
		# self._terminals[i] = a terminal was received at time i
		self._terminals = np.zeros((max_size, 1), dtype='uint8')
		# self._obs[key][i] is the value of observation[key] at time i

		self._full_states = [None] * max_size
		self._full_next_states = [None] * max_size
		self._params_list = [None] * max_size
		self._goals = [None] * max_size

		self._top = 0
		self._size = 0

		# Let j be any index in self._idx_to_future_obs_idx[i]
		# Then self._next_obs[j] is a valid next observation for observation i
		self._idx_to_future_obs_idx = [None] * max_size
		self._infos = [None] * max_size # fill infos


	def _get_a_batch(self, indices, data_list, func=(lambda x: x), to_np=False):
		batch_data = [func(data_list[x]) for x in indices]
		if to_np:
			batch_data = np.array(batch_data)
		return batch_data

	def num_steps_can_sample(self):
		return self._size

	def _sample_indices(self, batch_size):
		return np.random.randint(0, self._size, batch_size)

	def add_paths(self, paths):
		for path in paths:
			self.add_path(path)

	def add_path(self, path):
		path_len = len(path["actions"])
		for i, (state,
		        next_state,
		        params,
		        goal,
		        act,
		        done,
		        info) in enumerate(zip(
			path["full_states"],
			path["full_next_states"],
			path["params_list"],
			path["goals"],
			path["actions"],
			path["dones"],
			path["env_infos"]
		)):
			remains = path_len - i
			self._add_sample(state=state, next_state=next_state, params=params, goal=goal,
			                 act=act, done=done, info=info, remains=remains)

	def _add_sample(self, state, next_state, params, goal, act, done, info, remains):

		self._full_states[self._top] = state
		self._full_next_states[self._top] = next_state
		self._params_list[self._top] = params
		self._goals[self._top] = goal
		self._actions[self._top] = act
		self._terminals[self._top] = done
		self._infos[self._top] = info

		end_idx = self._top + remains
		if end_idx <= self.max_size:
			future_idx = np.arange(self._top, end_idx)
		else:
			num_wraps = end_idx - self.max_size
			future_idx = np.hstack((
				# Pre-wrap indices
				np.arange(self._top, self.max_size),
				# Post-wrap indices
				np.arange(0, num_wraps)
			))
		self._idx_to_future_obs_idx[self._top] = future_idx
		self._advance()

	def _advance(self):
		self._top = (self._top + 1) % self.max_size
		if self._size < self.max_size:
			self._size += 1

	def random_batch(self, batch_size, skill_info):
		# take in reward_fn for computing reward
		# may also take in params as well

		indices = self._sample_indices(batch_size)

		num_rollout_goals = int(batch_size * self.fraction_goals_rollout_goals)
		num_future_goals = batch_size - num_rollout_goals

		resampled_goals = self._get_a_batch(indices=indices,
		                                    data_list=self._goals,)
		params_list = self._get_a_batch(indices=indices,
		                                data_list=self._params_list)
		states = self._get_a_batch(indices=indices,
		                           data_list=self._full_states)
		next_states = self._get_a_batch(indices=indices,
		                                data_list=self._full_next_states)

		if num_future_goals > 0:
			future_indices = indices[-num_future_goals:]
			possible_future_obs_lens = np.array([
				len(self._idx_to_future_obs_idx[i]) for i in future_indices
			])
			# Faster than a naive for-loop.
			# See https://github.com/vitchyr/rlkit/pull/112 for details.
			next_obs_idxs = (
					np.random.random(num_future_goals) * possible_future_obs_lens
			).astype(np.int)
			future_obs_idxs = np.array([
				self._idx_to_future_obs_idx[ids][next_obs_idxs[i]]
				for i, ids in enumerate(future_indices)
			])

			sampled_future_states = self._get_a_batch(indices=future_obs_idxs,
			                                          data_list=self._full_next_states)
			sampled_params = self._get_a_batch(indices=future_obs_idxs,
			                                   data_list=self._params_list)

			for i in range(len(sampled_params)):
				params_list[-num_future_goals+i] = sampled_params[i]
				achieved_future_goal = skill_info["get_achieved_goal"](*sampled_params[i],
				                                                       state=sampled_future_states[i])
				resampled_goals[-num_future_goals+i] = SampElem(goal=achieved_future_goal,
				                                                wp_eef_yaw=None,
				                                                wp_eef_pos=None)
			# todo batch processing

		"""
		For example, the environments in this repo have batch-wise
		implementations of computing rewards:
	
		https://github.com/vitchyr/multiworld
		"""
		new_rewards = np.ones((batch_size, 1))
		new_obs = list()
		new_next_obs = list()
		for i in range(batch_size):
			new_rewards[i] = skill_info["reward_fn"](*params_list[i],
			                                         state=next_states[i],
			                                         goal_sample=resampled_goals[i])
			resampled_obs, _ = skill_info["get_state"](*params_list[i],
			                                           state=states[i],
			                                           goal_sample=resampled_goals[i])
			resampled_next_obs, _ = skill_info["get_state"](*params_list[i],
			                                                state=next_states[i],
			                                                goal_sample=resampled_goals[i])
			new_obs.append(resampled_obs)
			new_next_obs.append(resampled_next_obs)

		new_rewards = new_rewards.reshape(-1, 1)
		new_obs = np.array(new_obs)
		new_next_obs = np.array(new_next_obs)

		batch = {
			'observations': new_obs,
			'next_observations': new_next_obs,
			'rewards': new_rewards,
			'actions': self._actions[indices],
			'terminals': self._terminals[indices],
		}
		return batch

	def get_diagnostics(self):
		return {}

	def end_epoch(self, epoch):
		return

	def get_snapshot(self):
		return dict(
			max_size=self.max_size,
			fraction_goals_rollout_goals=self.fraction_goals_rollout_goals,
			_action_dim=self._action_dim,
			_idx_to_future_obs_idx=self._idx_to_future_obs_idx,
			_infos=self._infos,

			_full_states=self._full_states,
			_full_next_states=self._full_next_states,
			_actions=self._actions,
			_terminals=self._terminals,
			_goals=self._goals,
			_params_list=self._params_list,
			_top=self._top,
			_size=self._size,
		)

	def restore_from_snapshot(self, ss):
		for key in ss.keys():
			assert hasattr(self, key)
			setattr(self, key, ss[key])


# 1. _batch_infos: sample a batch of infos with indexes
# 2. add_path: also add env_info to buffer
# 3. random_batch: call compute_reward with env_infos