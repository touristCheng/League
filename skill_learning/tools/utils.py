from rlkit.torch.sac.policies import MakeDeterministic, TanhGaussianPolicy
from rlkit.torch.distributions import Delta
from rlkit.torch.core import torch_ify, elem_or_tuple_to_numpy
import rlkit.torch.pytorch_util as ptu
import matplotlib.pylab as plt
import torch
from abc import ABC, abstractmethod
import time
import os.path as osp

import numpy as np
from .pddl.data_structures import *
from .pddl.structs import Operator
from collections import namedtuple
import robosuite.utils.transform_utils as trans
from rlkit.torch.networks import ConcatMlp



OpInfo = namedtuple("OpInfo", ["name", "operator", "trainable",
                               "force_grip_cmd"])

debug = False
plot = False

class _reach_policy(object):

	STATES = ['INIT', 'LIFTED', 'HOVERING', "REACHED"]

	def __init__(self, safe_H, trs_th, yaw_th, max_steps):
		self._state = "INIT"
		self._safe_H = safe_H
		self._trs_th = trs_th
		self._yaw_th = yaw_th
		self._steps = 0
		self._max_steps = max_steps

	def reset(self,):
		self._state = "INIT"
		self._steps = 0

	def set_thresh(self, thresh):
		self._trs_th = thresh

	def set_safe_H(self, safe_H):
		self._safe_H = safe_H

	def set_max_steps(self, max_steps):
		self._max_steps = max_steps

	def finished(self):
		return self._state == "REACHED" or self._steps >= self._max_steps

	def update_state(self, cur_ee_pos, tar_ee_pos, cur_delta_yaw, tar_delta_yaw):
		def check_yaw(tar_delta_yaw, cur_delta_yaw, th):
			diff = abs(tar_delta_yaw + cur_delta_yaw) % (np.pi * 2)
			if min(diff, abs(diff-np.pi*2)) < th:
				return True

			# diff = (tar_delta_yaw + cur_delta_yaw) % (np.pi * 2)
			# if min(diff, abs(diff-np.pi*2)) < th:
			# 	return True
			# return False

		reached_lift = (cur_ee_pos[2] >= self._safe_H - self._trs_th)
		reached_xy = (np.linalg.norm(cur_ee_pos[:2] - tar_ee_pos[:2]) < self._trs_th)
		reached_yaw = check_yaw(tar_delta_yaw=tar_delta_yaw,
		                        cur_delta_yaw=cur_delta_yaw,
		                        th=self._yaw_th)
		reached_xyz = (np.linalg.norm(cur_ee_pos - tar_ee_pos) < self._trs_th)

		# print("check update: ", self._state)
		# print("horiz dis: ", np.linalg.norm(cur_ee_pos[:2] - tar_ee_pos[:2]))
		# print("yaw diff: ", (tar_delta_yaw + cur_delta_yaw) % (np.pi * 2), cur_delta_yaw, tar_delta_yaw)
		# print("reach xy and yaw", reached_xy, reached_yaw)

		if self._state == "INIT" and reached_lift:
			self._state = "LIFTED"
		elif self._state == "LIFTED" and reached_xy and reached_yaw:
			self._state = "HOVERING"
		elif self._state == "HOVERING" and reached_xyz:
			self._state = "REACHED"

	def get_action(self, cur_eef_pos, cur_eef_quat, tar_eef_pos, tar_grip_qpos, delta_yaw):

		def euler2axisangle(euler_v):
			return trans.quat2axisangle(trans.mat2quat(trans.euler2mat(euler_v)))

		def sample_intermediate_wp(cur_p, tar_p, max_d=0.03):
			dist = np.linalg.norm(tar_p - cur_p)
			norm = min(max_d, dist)
			wp = (tar_p - cur_p) / dist * norm + cur_p
			return wp

		cur_eef_mat = trans.quat2mat(cur_eef_quat)
		cur_eef_euler = trans.mat2euler(cur_eef_mat, "sxyz")
		cur_eef_yaw = cur_eef_euler[2]

		# init_eef_mat = trans.quat2mat(init_eef_quat)
		# init_eef_euler = trans.mat2euler(init_eef_mat, "sxyz")
		# init_eef_yaw = init_eef_euler[2]

		init_euler = np.array([np.pi, 0, -np.pi/2])
		init_axisangle = euler2axisangle(init_euler)
		tar_euler = init_euler.copy()
		tar_euler[2] += delta_yaw
		tar_axisangle = euler2axisangle(tar_euler)

		action = np.zeros((7, ))

		if self.finished():
			print("reach policy finished!")
			# should not reach here.
			raise

		if self._state == "INIT":
			action[:2] = cur_eef_pos[:2]
			# action[2] = self._safe_H
			action[2] = sample_intermediate_wp(cur_eef_pos[2], self._safe_H)
			action[3:6] = init_axisangle

		elif self._state == "LIFTED":
			# action[:2] = tar_eef_pos[:2]
			action[:2] = sample_intermediate_wp(cur_eef_pos[:2], tar_eef_pos[:2])
			action[2] = self._safe_H
			action[3:6] = tar_axisangle

		elif self._state == "HOVERING":
			action[:2] = tar_eef_pos[:2]
			# action[2] = tar_eef_pos[2]
			action[2] = sample_intermediate_wp(cur_eef_pos[2], tar_eef_pos[2])
			action[3:6] = tar_axisangle
		else:
			raise ValueError

		action[6] = tar_grip_qpos

		# update state
		self._steps += 1
		self.update_state(cur_ee_pos=cur_eef_pos, cur_delta_yaw=cur_eef_yaw,
		                  tar_ee_pos=tar_eef_pos, tar_delta_yaw=delta_yaw)

		return action

class ComposedPolicy(TanhGaussianPolicy):

	def __init__(self, obs_dim, action_dim, **kwargs):
		super(ComposedPolicy, self).__init__(obs_dim=obs_dim,
		                                     action_dim=action_dim,
		                                     **kwargs)
		self.prep_policy = _reach_policy(safe_H=1.1,
		                                 trs_th=0.006,
		                                 yaw_th=10/180*np.pi,
		                                 max_steps=150,)
		self.deterministic = False


	def reset(self, mode):
		self.prep_policy.reset()

		assert mode in ["Train", "Eval"]
		if mode == "Train":
			self.train()
			self.deterministic = False
		elif mode == "Eval":
			self.eval()
			self.deterministic = True

	def _get_prep_action(self, prep_info):
		tar_eef_pos = prep_info["wp_eef_pos"]
		delta_yaw = prep_info["delta_yaw"]
		cur_eef_pos = prep_info["eef_pos"]
		cur_eef_quat = prep_info["eef_quat"]
		grip_qpos = prep_info["grip_qpos"]

		action = self.prep_policy.get_action(cur_eef_pos=cur_eef_pos,
		                                     cur_eef_quat=cur_eef_quat,
		                                     tar_eef_pos=tar_eef_pos,
		                                     delta_yaw=delta_yaw,
		                                     tar_grip_qpos=grip_qpos)
		return action

	def _get_policy_action(self, obs_np, deterministic):
		if deterministic:
			dist = self._get_dist_from_np(obs_np)
			dist = Delta(dist.mle_estimate())
			actions = dist.sample()
			action = elem_or_tuple_to_numpy(actions)
		else:
			action, _ = super().get_action(obs_np=obs_np)

		if debug:
			action = next(self.sweep_policy)

		return action

	def get_action(self, obs_np, **kwargs):
		use_prep_policy = True
		prep_info = kwargs.get("prep_info", None)
		if prep_info is None:
			use_prep_policy = False
		if self.prep_policy.finished():
			use_prep_policy = False

		if use_prep_policy:
			action = self._get_prep_action(prep_info)
		else:
			action = self._get_policy_action(obs_np, self.deterministic)

		return action, use_prep_policy

class AbstractSkill(ABC):
	def __init__(self, *args, **kwargs):
		pass

	@abstractmethod
	def get_confidence(self, state, goal_sample, get_state):
		pass

	@abstractmethod
	def execute(self, env, goal_sample, max_steps, get_state, reward_fn,
	            check_success, force_grip_cmd, render):
		pass

class LearnedSkill(AbstractSkill):
	def __init__(self, policy, q_fn, device):
		super(LearnedSkill, self).__init__()
		self.policy = policy.to(device)
		self.q_fn = [q_i.to(device) for q_i in q_fn]
		self.device = device

	def get_confidence(self, state, goal_sample, get_state):

		obs_np, prep_info = get_state(state=state, desired_goal=goal_sample)
		action = self.policy._get_policy_action(obs_np=obs_np,
		                                        deterministic=True)

		v_score = []
		obs_t = torch.from_numpy(obs_np[None]).float().to(self.device) # (1, -1)
		action_t = torch.from_numpy(action[None]).float().to(self.device) # (1, -1)
		assert len(obs_t.shape) == 2
		assert len(action_t.shape) == 2

		for q_i in self.q_fn:
			q_val = q_i(obs_t, action_t).item()
			dis = np.exp(-q_val)
			print('check q_val and dis: ', q_val, dis)
			# add scale here.
			v_score.append(dis)
		return np.mean(v_score)

	def execute(self, env, goal_sample, max_steps, get_state, reward_fn,
	            check_success, force_grip_cmd, render):
		rewards = []
		progress = []
		steps = 0
		full_state = env.get_full_state()
		self.policy.reset("Eval")

		prep_fin_step = None

		while steps < max_steps:
			obs_np, prep_info = get_state(state=full_state, goal_sample=goal_sample)
			action, prep = self.policy.get_action(obs_np=obs_np,
			                                      **{"prep_info": prep_info})

			if debug or plot:
				if not prep and prep_fin_step is None:
					prep_fin_step = steps

			use_delta = not prep
			full_state, prog_perc, _, _ = env.step(action, use_delta)
			progress.append(prog_perc)
			if reward_fn:
				reward = reward_fn(state=full_state,
				                   goal_sample=goal_sample)
				rewards.append(reward)
			if render:
				env.render()
			steps += 1
			success = check_success(state=full_state,
			                        goal_sample=goal_sample)
			if success:
				break

		if debug or plot:
			plt.plot(rewards)
			plt.plot(progress)
			plt.vlines(prep_fin_step, 0, 1, colors="red", linestyles="dashed")
			plt.plot()
			plt.show()
		if debug:
			success = True

		return ExeRes(success=success, rewards=rewards, progress=progress,
		              ending_state=full_state, goal_sample=goal_sample)


def export_skill_models(operator: Operator, learner, device):
	models = learner.export_models()
	skill_model = LearnedSkill(policy=models["policy"],
	                           q_fn=models["q_fn"],
	                           device=device,
	                           )
	operator.update_models(skill_model)
	return operator

def load_model_from_pkl(operator, pkl_path, device="cpu"):
	skill_info = operator._skill_info
	action_dim = skill_info["action_dim"]
	obs_dim = skill_info["obs_dim"]
	policy = ComposedPolicy(obs_dim=obs_dim,
	                        action_dim=action_dim,
	                        hidden_sizes=[256, 256],)
	qf1 = ConcatMlp(
		input_size=obs_dim + action_dim,
		output_size=1,
		hidden_sizes=[256, 256],
	)
	qf2 = ConcatMlp(
		input_size=obs_dim + action_dim,
		output_size=1,
		hidden_sizes=[256, 256],
	)

	if osp.exists(pkl_path):
		pkl = torch.load(pkl_path, map_location='cpu')
		policy.load_state_dict(pkl["policy_state_dict"])
		qf1.load_state_dict(pkl["qf1_state_dict"])
		qf2.load_state_dict(pkl["qf2_state_dict"])
	else:
		print("WARNING: No CKPT Founded!")

	skill_model = LearnedSkill(policy=policy,
	                           q_fn=[qf2, qf1],
	                           device=device,
	                           )

	operator.update_models(skill_model)
	return operator
