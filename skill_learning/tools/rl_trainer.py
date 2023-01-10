from collections import OrderedDict, namedtuple
import numpy as np
import torch
import torch.optim as optim
from torch import nn as nn
from rlkit.torch.core import np_to_pytorch_batch

import rlkit.torch.pytorch_util as ptu
from rlkit.core.eval_util import create_stats_ordered_dict
from rlkit.core.logging import add_prefix

import gtimer as gt

SACLosses = namedtuple(
	'SACLosses',
	'policy_loss qf1_loss qf2_loss alpha_loss',
)

def optimizer_to(optim, device):
	for param in optim.state.values():
		# Not sure there are any global tensors in the state dict
		if isinstance(param, torch.Tensor):
			param.data = param.data.to(device)
			if param._grad is not None:
				param._grad.data = param._grad.data.to(device)
		elif isinstance(param, dict):
			for subparam in param.values():
				if isinstance(subparam, torch.Tensor):
					subparam.data = subparam.data.to(device)
					if subparam._grad is not None:
						subparam._grad.data = subparam._grad.data.to(device)

class SACTrainer(object):
	def __init__(
			self,
			policy,
			qf1,
			qf2,
			target_qf1,
			target_qf2,
			action_dim=None,
			discount=0.99,
			reward_scale=1.0,

			policy_lr=1e-3,
			qf_lr=1e-3,
			optimizer_class=optim.Adam,

			soft_target_tau=1e-2,
			target_update_period=1,
			plotter=None,
			render_eval_paths=False,

			use_automatic_entropy_tuning=True,
			target_entropy=None,
	):
		super().__init__()
		self.action_dim = action_dim
		self.policy = policy
		self.qf1 = qf1
		self.qf2 = qf2
		self.target_qf1 = target_qf1
		self.target_qf2 = target_qf2
		self.soft_target_tau = soft_target_tau
		self.target_update_period = target_update_period

		self.use_automatic_entropy_tuning = use_automatic_entropy_tuning
		if self.use_automatic_entropy_tuning:
			if target_entropy is None:
				# Use heuristic value from SAC paper
				self.target_entropy = -np.prod(
					self.action_dim).item()
			else:
				self.target_entropy = target_entropy
			self.log_alpha = ptu.zeros(1, requires_grad=True)
			self.alpha_optimizer = optimizer_class(
				[self.log_alpha],
				lr=policy_lr,
			)

		self.plotter = plotter
		self.render_eval_paths = render_eval_paths

		self.qf_criterion = nn.MSELoss()
		self.vf_criterion = nn.MSELoss()

		self.policy_optimizer = optimizer_class(
			self.policy.parameters(),
			lr=policy_lr,
		)
		self.qf1_optimizer = optimizer_class(
			self.qf1.parameters(),
			lr=qf_lr,
		)
		self.qf2_optimizer = optimizer_class(
			self.qf2.parameters(),
			lr=qf_lr,
		)

		self.discount = discount
		self.reward_scale = reward_scale
		self._n_train_steps_total = 0
		self._need_to_update_eval_statistics = True
		eval_stat_keys = ['QF1 Loss', 'QF2 Loss', 'Policy Loss', 'Q1 Predictions Mean', 'Q1 Predictions Std',
		                  'Q1 Predictions Max', 'Q1 Predictions Min', 'Q2 Predictions Mean', 'Q2 Predictions Std',
		                  'Q2 Predictions Max', 'Q2 Predictions Min', 'Q Targets Mean', 'Q Targets Std',
		                  'Q Targets Max', 'Q Targets Min', 'Log Pis Mean', 'Log Pis Std', 'Log Pis Max',
		                  'Log Pis Min', 'policy/mean Mean', 'policy/mean Std', 'policy/mean Max', 'policy/mean Min',
		                  'policy/normal/std Mean', 'policy/normal/std Std', 'policy/normal/std Max',
		                  'policy/normal/std Min', 'policy/normal/log_std Mean', 'policy/normal/log_std Std',
		                  'policy/normal/log_std Max', 'policy/normal/log_std Min']
		self.eval_statistics = OrderedDict({k: np.nan for k in eval_stat_keys})

	def train(self, np_batch):
		batch = np_to_pytorch_batch(np_batch)
		self.train_from_torch(batch)

	def train_from_torch(self, batch):
		gt.blank_stamp()
		losses, stats = self.compute_loss(
			batch,
			skip_statistics=not self._need_to_update_eval_statistics,
		)
		"""
		Update networks
		"""
		if self.use_automatic_entropy_tuning:
			self.alpha_optimizer.zero_grad()
			losses.alpha_loss.backward()
			self.alpha_optimizer.step()

		self.policy_optimizer.zero_grad()
		losses.policy_loss.backward()
		self.policy_optimizer.step()

		self.qf1_optimizer.zero_grad()
		losses.qf1_loss.backward()
		self.qf1_optimizer.step()

		self.qf2_optimizer.zero_grad()
		losses.qf2_loss.backward()
		self.qf2_optimizer.step()

		self._n_train_steps_total += 1

		self.try_update_target_networks()
		if self._need_to_update_eval_statistics:
			self.eval_statistics = stats
			# Compute statistics using only one batch per epoch
			self._need_to_update_eval_statistics = False
		gt.stamp('sac training', unique=False)

	def try_update_target_networks(self):
		if self._n_train_steps_total % self.target_update_period == 0:
			self.update_target_networks()

	def update_target_networks(self):
		ptu.soft_update_from_to(
			self.qf1, self.target_qf1, self.soft_target_tau
		)
		ptu.soft_update_from_to(
			self.qf2, self.target_qf2, self.soft_target_tau
		)

	def compute_loss(
			self,
			batch,
			skip_statistics=False,
	):
		rewards = batch['rewards']
		terminals = batch['terminals']
		obs = batch['observations']
		actions = batch['actions']
		next_obs = batch['next_observations']

		"""
		Policy and Alpha Loss
		"""
		dist = self.policy(obs)
		new_obs_actions, log_pi = dist.rsample_and_logprob()
		log_pi = log_pi.unsqueeze(-1)
		if self.use_automatic_entropy_tuning:
			alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
			alpha = self.log_alpha.exp()
		else:
			alpha_loss = 0
			alpha = 0.2

		q_new_actions = torch.min(
			self.qf1(obs, new_obs_actions),
			self.qf2(obs, new_obs_actions),
		)
		policy_loss = (alpha*log_pi - q_new_actions).mean()

		"""
		QF Loss
		"""
		q1_pred = self.qf1(obs, actions)
		q2_pred = self.qf2(obs, actions)
		next_dist = self.policy(next_obs)
		new_next_actions, new_log_pi = next_dist.rsample_and_logprob()
		new_log_pi = new_log_pi.unsqueeze(-1)
		target_q_values = torch.min(
			self.target_qf1(next_obs, new_next_actions),
			self.target_qf2(next_obs, new_next_actions),
		) - alpha * new_log_pi

		q_target = self.reward_scale * rewards + (1. - terminals) * self.discount * target_q_values
		qf1_loss = self.qf_criterion(q1_pred, q_target.detach())
		qf2_loss = self.qf_criterion(q2_pred, q_target.detach())

		"""
		Save some statistics for eval
		"""
		eval_statistics = OrderedDict()
		if not skip_statistics:
			eval_statistics['QF1 Loss'] = np.mean(ptu.get_numpy(qf1_loss))
			eval_statistics['QF2 Loss'] = np.mean(ptu.get_numpy(qf2_loss))
			eval_statistics['Policy Loss'] = np.mean(ptu.get_numpy(
				policy_loss
			))
			eval_statistics.update(create_stats_ordered_dict(
				'Q1 Predictions',
				ptu.get_numpy(q1_pred),
			))
			eval_statistics.update(create_stats_ordered_dict(
				'Q2 Predictions',
				ptu.get_numpy(q2_pred),
			))
			eval_statistics.update(create_stats_ordered_dict(
				'Q Targets',
				ptu.get_numpy(q_target),
			))
			eval_statistics.update(create_stats_ordered_dict(
				'Log Pis',
				ptu.get_numpy(log_pi),
			))
			policy_statistics = add_prefix(dist.get_diagnostics(), "policy/")
			eval_statistics.update(policy_statistics)
			if self.use_automatic_entropy_tuning:
				eval_statistics['Alpha'] = alpha.item()
				eval_statistics['Alpha Loss'] = alpha_loss.item()

		loss = SACLosses(
			policy_loss=policy_loss,
			qf1_loss=qf1_loss,
			qf2_loss=qf2_loss,
			alpha_loss=alpha_loss,
		)

		return loss, eval_statistics

	def get_diagnostics(self):
		stats = dict()
		stats.update(self.eval_statistics)
		return stats

	def end_epoch(self, epoch):
		self._need_to_update_eval_statistics = True

	@property
	def networks(self):
		nets = [self.policy,
		        self.qf1,
		        self.qf2,
		        self.target_qf1,
		        self.target_qf2,]
		if self.use_automatic_entropy_tuning:
			nets.append(self.log_alpha)
		return nets

	@property
	def optimizers(self):
		opts = [self.qf1_optimizer,
				self.qf2_optimizer,
				self.policy_optimizer,]
		if self.use_automatic_entropy_tuning:
			opts.append(self.alpha_optimizer)
		return opts

	def get_snapshot(self):
		snapshot = dict(
			policy_state_dict=self.policy.state_dict(),
			policy_optim_state_dict=self.policy_optimizer.state_dict(),

			qf1_state_dict=self.qf1.state_dict(),
			qf1_optim_state_dict=self.qf1_optimizer.state_dict(),
			target_qf1_state_dict=self.target_qf1.state_dict(),

			qf2_state_dict=self.qf2.state_dict(),
			qf2_optim_state_dict=self.qf2_optimizer.state_dict(),
			target_qf2_state_dict=self.target_qf2.state_dict(),

			use_automatic_entropy_tuning=self.use_automatic_entropy_tuning,

			eval_statistics=self.eval_statistics,
			_n_train_steps_total=self._n_train_steps_total,
			_need_to_update_eval_statistics=self._need_to_update_eval_statistics
		)
		if self.use_automatic_entropy_tuning:
			snapshot.update({"log_alpha": self.log_alpha,
			                 "alpha_optim_state_dict": self.alpha_optimizer.state_dict()})
		return snapshot

	def restore_from_snapshot(self, ss):

		policy_state_dict, policy_optim_state_dict = ss['policy_state_dict'], ss['policy_optim_state_dict']

		self.policy.load_state_dict(policy_state_dict)
		self.policy_optimizer.load_state_dict(policy_optim_state_dict)

		qf1_state_dict, qf1_optim_state_dict = ss['qf1_state_dict'], ss['qf1_optim_state_dict']
		target_qf1_state_dict = ss['target_qf1_state_dict']

		self.qf1.load_state_dict(qf1_state_dict)
		self.qf1_optimizer.load_state_dict(qf1_optim_state_dict)
		self.target_qf1.load_state_dict(target_qf1_state_dict)

		qf2_state_dict, qf2_optim_state_dict = ss['qf2_state_dict'], ss['qf2_optim_state_dict']
		target_qf2_state_dict = ss['target_qf2_state_dict']

		self.qf2.load_state_dict(qf2_state_dict)
		self.qf2_optimizer.load_state_dict(qf2_optim_state_dict)
		self.target_qf2.load_state_dict(target_qf2_state_dict)

		if ss["use_automatic_entropy_tuning"]:
			log_alpha, alpha_optim_state_dict = ss['log_alpha'], ss['alpha_optim_state_dict']
			self.log_alpha.data.copy_(log_alpha)
			self.alpha_optimizer.load_state_dict(alpha_optim_state_dict)
			self.use_automatic_entropy_tuning = True
		else:
			self.use_automatic_entropy_tuning = False

		self.eval_statistics = ss['eval_statistics']
		self._n_train_steps_total = ss['_n_train_steps_total']
		self._need_to_update_eval_statistic = ss['_need_to_update_eval_statistics']

class HERTrainer(object):
	def __init__(self, base_trainer):
		super().__init__()
		self._base_trainer = base_trainer
		self._num_train_steps = 0

	def train(self, np_batch):
		self._num_train_steps += 1
		batch = np_to_pytorch_batch(np_batch)
		self.train_from_torch(batch)

	def train_from_torch(self, data):
		obs = data['observations']
		next_obs = data['next_observations']
		goals = data['resampled_goals']
		data['observations'] = torch.cat((obs, goals), dim=1)
		data['next_observations'] = torch.cat((next_obs, goals), dim=1)
		self._base_trainer.train_from_torch(data)

	def get_diagnostics(self):
		return self._base_trainer.get_diagnostics()

	def end_epoch(self, epoch):
		self._base_trainer.end_epoch(epoch)

	@property
	def networks(self):
		return self._base_trainer.networks

	@property
	def optimizers(self):
		return self._base_trainer.optimizers

	def get_snapshot(self):
		return self._base_trainer.get_snapshot()

	def restore_from_snapshot(self, ss):
		return self._base_trainer.restore_from_snapshot(ss)
