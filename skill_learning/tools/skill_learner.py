import abc
import torch
import torch.nn as nn
from functools import partial
from rlkit.core import logger, eval_util
# from rlkit.torch.sac.sac import SACTrainer
# from rlkit.torch.her.her import HERTrainer
from rlkit.torch.networks import ConcatMlp

from .rl_path_collector import GoalConditionedPathCollectorPlus
from .rl_replay_buffer import ObsDictRelabelingBufferPlus
from .rl_trainer import SACTrainer, HERTrainer, optimizer_to

import numpy as np
import os.path as osp
import os
import gtimer as gt
import copy
from collections import OrderedDict
from .utils import ComposedPolicy

def _get_epoch_timings():
	times_itrs = gt.get_times().stamps.itrs
	times = OrderedDict()
	epoch_time = 0
	for key in sorted(times_itrs):
		time = times_itrs[key][-1]
		epoch_time += time
		times['time/{} (s)'.format(key)] = time
	times['time/epoch (s)'] = epoch_time
	times['time/total (s)'] = gt.get_times().total
	return times

def get_generic_path_info(paths, stat_prefix=''):
	"""
	Get an OrderedDict with a bunch of statistic names and values.
	"""
	all_keys = ['Rewards Mean', 'Rewards Std', 'Rewards Max', 'Rewards Min', 'Returns Mean', 'Returns Std', 'Returns Max',
	            'Returns Min', 'Actions Mean', 'Actions Std', 'Actions Max', 'Actions Min', 'Num Paths', 'Average Returns',
	            'Task Progress Avg']
	statistics = OrderedDict({k: np.nan for k in all_keys})

	if len(paths) == 0:
		return statistics
	returns = [sum(path["rewards"]) for path in paths]

	rewards = np.vstack([path["rewards"] for path in paths])
	statistics.update(eval_util.create_stats_ordered_dict('Rewards', rewards,
	                                            stat_prefix=stat_prefix))
	statistics.update(eval_util.create_stats_ordered_dict('Returns', returns,
	                                            stat_prefix=stat_prefix))
	actions = [path["actions"] for path in paths]
	if len(actions[0].shape) == 1:
		actions = np.hstack([path["actions"] for path in paths])
	else:
		actions = np.vstack([path["actions"] for path in paths])
	statistics.update(eval_util.create_stats_ordered_dict(
		'Actions', actions, stat_prefix=stat_prefix
	))
	statistics['Num Paths'] = len(paths)
	statistics[stat_prefix + 'Average Returns'] = eval_util.get_average_returns(paths)
	statistics['Task Progress Avg'] = np.mean([np.mean(path["task_progress"]) for path in paths])

	return statistics

def setup_utils(env, variant, skill_info):
	obs_dim = skill_info["obs_dim"]
	action_dim = skill_info["action_dim"]

	replay_buffer = ObsDictRelabelingBufferPlus(
		action_dim=action_dim,
		**variant["replay_buffer_kwargs"],
	)

	qf1 = ConcatMlp(
		input_size=obs_dim + action_dim,
		output_size=1,
		**variant['qf_kwargs']
	)
	qf2 = ConcatMlp(
		input_size=obs_dim + action_dim,
		output_size=1,
		**variant['qf_kwargs']
	)
	target_qf1 = ConcatMlp(
		input_size=obs_dim + action_dim,
		output_size=1,
		**variant['qf_kwargs']
	)
	target_qf2 = ConcatMlp(
		input_size=obs_dim + action_dim,
		output_size=1,
		**variant['qf_kwargs']
	)

	policy = ComposedPolicy(obs_dim=obs_dim,
	                        action_dim=action_dim,
	                        **variant['policy_kwargs'])

	trainer = SACTrainer(
		policy=policy,
		qf1=qf1,
		qf2=qf2,
		target_qf1=target_qf1,
		target_qf2=target_qf2,
		action_dim=action_dim,
		**variant['sac_trainer_kwargs']
	)

	expl_path_collector = GoalConditionedPathCollectorPlus(
		env=env,
		render=variant["render"],
	)
	return trainer, replay_buffer, expl_path_collector

class SkillLearner(object):
	def __init__(self,
	             exploration_env,
	             op_name,
	             skill_info,
	             variant,
	             log_dir,
	             save_model_freq,
	             save_snapshot_freq,
	             batch_size,
	             max_path_length,
	             num_trains_per_round = 100,
	             min_num_steps_before_training = 1000,
	             num_expl_steps_per_train_loop=3000,
	             ):
		self.expl_env = exploration_env
		self.op_name = op_name
		self.skill_info = skill_info

		self.batch_size = batch_size
		self.max_path_length = max_path_length
		self.num_trains_per_round = num_trains_per_round
		self.min_num_steps_before_training = min_num_steps_before_training
		self.epoch = 0
		self.num_expl_steps_per_train_loop = num_expl_steps_per_train_loop
		self.log_dir = log_dir
		self.save_model_freq = save_model_freq
		self.save_snapshot_freq = save_snapshot_freq

		self.device = None

		# setup policy trainer, buffer, and path collector
		trainer, replay_buffer, path_collector =\
			setup_utils(env=exploration_env,
			            variant=variant,
			            skill_info=skill_info)
		self.trainer = trainer
		self.replay_buffer = replay_buffer
		self.expl_data_collector = path_collector


	def explore(self, data_frames):
		networks = self.trainer.networks
		expl_steps = 0
		while True:
			paths = []
			for data in data_frames:
				assert data.op_name == self.op_name
				self.expl_env.set_sim_state(data.sim_state)

				params = copy.deepcopy(data.params)
				goal_sample = copy.deepcopy(data.goal_sample)

				expl_paths = self.expl_data_collector.collect_new_paths(
					agent=networks[0],
					params=params,
					goal_sample=goal_sample,
					skill_info=self.skill_info,
					max_path_length=self.max_path_length,
				)
				paths.extend(expl_paths)
				path_lens = [len(p["actions"]) for p in expl_paths]
				expl_steps += sum(path_lens)

			self.replay_buffer.add_paths(paths)
			if expl_steps > self.num_expl_steps_per_train_loop and\
					self.replay_buffer.num_steps_can_sample() >= self.min_num_steps_before_training:
				break


	def train(self,):
		"""Negative epochs are offline, positive epochs are online"""
		self.offline_rl = self.epoch < 0

		self._begin_epoch(self.epoch)
		self._try_to_train_one_epoch()
		# self._end_epoch(self.epoch)
		self.epoch += 1

	def _try_to_train_one_epoch(self):
		if self.replay_buffer.num_steps_can_sample() >= self.min_num_steps_before_training:
			# maybe set a interval to collect more path before each training mode
			self.training_mode(True)
			for _ in range(self.num_trains_per_round):
				# reward_fn = self.reward_fn
				train_data = self.replay_buffer.random_batch(batch_size=self.batch_size,
				                                             skill_info=self.skill_info)
				self.trainer.train(train_data)
			gt.stamp('training', unique=False)
			self.training_mode(False)

	def _begin_epoch(self, epoch):
		pass

	def _end_epoch(self, epoch):
		# gt.stamp('saving')
		# self._log_stats(epoch)

		self.expl_data_collector.end_epoch(epoch)
		self.replay_buffer.end_epoch(epoch)
		self.trainer.end_epoch(epoch)

		save_dir = osp.join(self.log_dir, f"{self.op_name}")
		os.makedirs(save_dir, exist_ok=True)
		logger.set_snapshot_dir(save_dir)

		snapshot = self._get_snapshot()
		snapshot["epoch"] = self.epoch

		if epoch % self.save_snapshot_freq == 0:
			file_name = osp.join(logger._snapshot_dir, 'snapshot.pkl')
			torch.save(snapshot, file_name)
		if epoch % self.save_model_freq == 0:
			file_name = osp.join(logger._snapshot_dir, 'model_%d.pkl' % epoch)
			weights = snapshot["trainer"]
			torch.save(weights, file_name)
		file_name = osp.join(logger._snapshot_dir, 'model_latest.pkl')
		weights = snapshot["trainer"]
		torch.save(weights, file_name)

		# logger.save_itr_params(epoch, snapshot)


	def _get_snapshot(self):
		snapshot = {}
		snapshot["trainer"] = self.trainer.get_snapshot()
		snapshot["exploration"] = self.expl_data_collector.get_snapshot()
		snapshot["replay_buffer"] = self.replay_buffer.get_snapshot()

		return snapshot

	def _log_stats(self, epoch):
		"""
		Replay Buffer
		"""
		logger.record_dict(
			self.replay_buffer.get_diagnostics(),
			prefix=f"{self.op_name}/replay_buffer/"
		)

		"""
		Trainer
		"""
		logger.record_dict(self.trainer.get_diagnostics(), prefix=f"{self.op_name}/trainer/")

		"""
		Exploration
		"""
		logger.record_dict(
			self.expl_data_collector.get_diagnostics(),
			prefix=f"{self.op_name}/expl/"
		)
		expl_paths = self.expl_data_collector.get_epoch_paths()

		if hasattr(self.expl_env, 'get_diagnostics'):
			logger.record_dict(
				self.expl_env.get_diagnostics(expl_paths),
				prefix=f"{self.op_name}/expl/",
			)

		path_stat = get_generic_path_info(expl_paths)
		logger.record_dict(
			path_stat,
			prefix=f"{self.op_name}/expl/",
		)

		"""
		Misc
		"""
		# gt.stamp('logging')
		logger.record_tabular(f"{self.op_name}/epoch", epoch)

	def to(self, device):
		self.device = device
		for net in self.trainer.networks:
			net.to(device)
		for opt in self.trainer.optimizers:
			optimizer_to(opt, device)

	def training_mode(self, mode):
		for net in self.trainer.networks:
			if isinstance(net, nn.Module):
				net.train(mode)

	def export_models(self):
		networks = self.trainer.networks
		policy = copy.deepcopy(networks[0])
		policy.eval()
		qf1 = copy.deepcopy(networks[1])
		qf1.eval()
		qf2 = copy.deepcopy(networks[2])
		qf2.eval()

		return dict(policy=policy,
		            q_fn=[qf1, qf2])

	def restore(self, load_path):
		logger.log(f"load checkpoint from {load_path} ...")
		pkl = torch.load(load_path, map_location='cpu')

		self.trainer.restore_from_snapshot(pkl["trainer"])
		self.expl_data_collector.restore_from_snapshot(pkl["exploration"])
		self.replay_buffer.restore_from_snapshot(pkl["replay_buffer"])
		self.epoch = int(pkl["epoch"]) + 1
		logger.log(f"load successfully!")
