from tools.pddl.structs import *
from tools.pddl.data_structures import SampElem
from pddlgym.structs import Anti

import numpy as np
from collections import OrderedDict, namedtuple
from robosuite_task_zoo.environments.manipulation import PegInHoleBase
import robosuite.utils.transform_utils as trans


DEFAULT_PEG_IN_HOLE_CONFIG = {
	'large_hole': False,
	'd_weight': 1,
	't_weight': 5,
	'cos_weight': 1,
	'scale_by_cos': True,
	'scale_by_d': True,
	'cos_tanh_mult': 3.0,
	'd_tanh_mult': 15.0,
	't_tanh_mult': 7.5,
	'limit_init_ori': True,
	'lift_pos_offset': 0.3,
}

class PegInHoleEnv(PegInHoleBase):
	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)

		self.peg_type = Type("peg")
		self.hole_type = Type("hole")
		self.pose_type = ContinuousType("pose")
		self.pose_type.set_sampler(lambda rng: rng.rand(1))

		self.peg_entity2sensor_name = OrderedDict()
		for ind, (_, name) in enumerate(self.peg_id2sensor_name.items()):
			peg_i = self.peg_type(f"peg{ind}")
			self.peg_entity2sensor_name[peg_i] = name

		self.hole_entity2sensor_name = OrderedDict()
		for ind, (_, name) in enumerate(self.hole_id2sensor_name.items()):
			hole_i = self.hole_type(f"hole{ind}")
			self.hole_entity2sensor_name[hole_i] = name

		self.IsPeg = Predicate("IsPeg", 1, holds=self._IsPeg_holds,
		                       var_types=[self.peg_type])

		self.IsHole = Predicate("IsHole", 1, holds=self._IsHole_holds,
		                        var_types=[self.hole_type])

		self.HandEmpty = Predicate("HandEmpty", 0, is_action_pred=False, holds=self._HandEmpty_holds,
		                           var_types=[])

		self.Holding = Predicate("Holding", 1, is_action_pred=False, holds=self._Holding_holds,
		                         var_types=[self.peg_type])

		self.Clear = Predicate("Clear", 1, is_action_pred=False, holds=self._Clear_holds,
		                       var_types=[self.hole_type])

		self.In = Predicate("In", 2, is_action_pred=False, holds=self._In_holds,
		                    var_types=[self.peg_type, self.hole_type])

		self.Pick = Predicate("Pick", 2, is_action_pred=True, sampler=self._pick_sampler,
		                      var_types=[self.peg_type, self.pose_type])

		self.Insert = Predicate("Insert", 2, is_action_pred=True, sampler=self._insert_sampler,
		                        var_types=[self.peg_type, self.hole_type])

		self.PickOp = make_operator(action=self.Pick("?peg", "?pose"),
		                            trainable=True,
		                            preconds=[self.IsPeg("?peg"), self.HandEmpty()],
		                            effects=[Anti(self.HandEmpty()), self.Holding("?peg")],
		                            model=None,
		                            skill_info=dict(reward_fn=self._pick_reward_fn,
		                                            get_state=self._pick_get_state,
		                                            get_achieved_goal=self._pick_get_achieved_goal,
		                                            check_success=self._pick_check_success,
		                                            force_grip_cmd=None,
													action_dim=5,
													obs_dim=38
		                                            ),
		                            )

		self.InsertOp = make_operator(action=self.Insert("?peg", "?hole"),
		                              trainable=True,
		                              preconds=[self.IsPeg("?peg"), self.Holding("?peg"),
		                                        self.IsHole("?hole"), self.Clear("?hole")],
		                              effects=[Anti(self.Clear("?hole")), self.In("?peg", "?hole"),
		                                       Anti(self.Holding("?peg")), self.HandEmpty()],
		                              model=None,
		                              skill_info=dict(reward_fn=self._insert_reward_fn,
		                                              get_state=self._insert_get_state,
		                                              get_achieved_goal=self._insert_get_achieved_goal,
		                                              check_success=self._insert_check_success,
		                                              force_grip_cmd=None,
		                                              action_dim=5,
		                                              obs_dim=41,
		                                              ),
		                              )

	@staticmethod
	def _IsPeg_holds(state, obj):
		return obj in state and obj.var_type == "peg"

	@staticmethod
	def _IsHole_holds(state, obj):
		return obj in state and obj.var_type == "hole"

	@staticmethod
	def _HandEmpty_holds(state):
		for obj in state:
			if obj.var_type == "peg" and state[obj]["grasped"]:
				return False
		return True

	@staticmethod
	def _Holding_holds(state, peg):
		return peg.var_type == "peg" and state[peg]["grasped"]

	@staticmethod
	def _Clear_holds(state, hole):
		for obj in state:
			if obj.var_type == "peg" and PegInHoleEnv._In_holds(state=state, peg=obj, hole=hole):
				return False
		return True

	@staticmethod
	def _In_holds(state, peg, hole):
		peg_state = state[peg]
		hole_state = state[hole]
		t, d, cos = PegInHoleEnv._compute_orientation(peg_state=peg_state, hole_state=hole_state)

		return d < 0.05 and -0.05 <= t <= 0.05 and cos > 0.95

	@staticmethod
	def _pick_sampler(*args, state, rng):
		tar_obj = args[0]

		pose_sampler = args[1].var_type.sample
		offset = pose_sampler(rng).value

		tip_pos = state[tar_obj]["tip"]
		delta_eef_yaw = 0
		# todo calc rotation

		eef_quat = state[robot]["eef_quat"]
		grip_qpos = state[robot]["gripper_qpos"]
		grip_qpos = -1

		wp_eef_pos = tip_pos + np.array([0, 0, 0.04])

		cur_tip_pos = state[tar_obj]["tip"]
		goal = cur_tip_pos + np.array([0, 0, 0.04])

		# waypoint can be None
		return SampElem(wp_eef_pos=wp_eef_pos, grip_qpos=grip_qpos,
		                delta_yaw=delta_eef_yaw, goal=goal)

	@staticmethod
	def _pick_get_state(*args, state, goal_sample: SampElem):
		'''
		get continuous state of related objects for policy input@1
		'''

		prep_info = dict()
		prep_info["wp_eef_pos"] = goal_sample.wp_eef_pos
		prep_info["delta_yaw"] = goal_sample.delta_yaw
		prep_info["grip_qpos"] = goal_sample.grip_qpos
		prep_info["eef_pos"] = state[robot]["eef_pos"]
		prep_info["eef_quat"] = state[robot]["eef_quat"]

		robot_state_flat = []
		for k, v in state[robot].items():
			robot_state_flat.extend(list(v))

		peg_state = state[args[0]]

		skill_state = list(peg_state["tip"]) + list(peg_state["grip_dist"]) + \
		              list(peg_state["quat"]) + robot_state_flat + list(goal_sample.goal)

		skill_state = np.array(skill_state)

		return skill_state, prep_info

	@staticmethod
	def _pick_get_achieved_goal(*args, state):
		'''
		get continuous state of goal related objects for checking success and computing reward,
		should have same size as desired goal
		'''
		tar_obj = args[0]
		achieved = state[tar_obj]["tip"]
		return achieved

	@staticmethod
	def _pick_reward_fn(*args, state, goal_sample):

		def grip_rew():
			h_dist = abs(tar_obj_state["grip_dist"][2])
			gp_reward = 0.
			qpos = state[robot]["gripper_qpos"]
			gp_dist = abs(qpos[0] - qpos[1])
			if h_dist < 0.009:
				gp_reward = (1 - np.tanh(30.0 * gp_dist))
			return gp_reward

		reward = 0.0
		if PegInHoleEnv._pick_check_success(*args, state=state, goal_sample=goal_sample):
			reward = 2.5
		else:
			tar_obj_state = state[args[0]]
			grip_dist = np.linalg.norm(tar_obj_state["grip_dist"])
			r_reach = (1 - np.tanh(10.0 * grip_dist))
			reward += r_reach

			# reward += grip_rew() * 0.25
			grasped = tar_obj_state["grasped"]
			if grasped:
				reward += 0.25

		reward /= 2.5

		return reward

	@staticmethod
	def _pick_check_success(*args, state, goal_sample):
		achieved_goal = PegInHoleEnv._pick_get_achieved_goal(*args, state=state)
		desired_goal = goal_sample.goal
		assert len(achieved_goal) == len(desired_goal)
		# check_xy = np.linalg.norm(achieved_goal[:2]-desired_goal[:2]) < 0.005
		check_z = (achieved_goal[2] - desired_goal[2]) >= 0

		tar_obj_state = state[args[0]]
		grasped = tar_obj_state["grasped"]
		return check_z and grasped

	@staticmethod
	def _insert_sampler(*args, state, rng):
		'''
		return wp_ee_pose, goal_state
		'''
		tar_peg = args[0]
		tar_hole = args[1]
		center = state[tar_hole]["pos"]

		hole_mat = state[tar_hole]["mat"]
		hole_mat.shape = (3, 3)
		#
		hole_normal = hole_mat @ np.array([1, 0, 0])
		wp_eef_pos = -0.3 * hole_normal + center

		peg_mat = state[tar_peg]["mat"]
		peg_mat.shape = (3, 3)
		peg_normal = peg_mat @ np.array([1, 0, 0])

		hole_euler = trans.mat2euler(hole_mat, "sxyz")
		hole_yaw = hole_euler[2]

		peg_euler = trans.mat2euler(peg_mat, "sxyz")
		peg_yaw = peg_euler[2]


		delta_yaw = (-hole_yaw + peg_yaw) % (np.pi * 2)

		eef_quat = state[robot]["eef_quat"]
		grip_qpos = state[robot]["gripper_qpos"]
		grip_qpos = 1

		# wp_pos += 0.02 * np.random.uniform(-1, 1, size=(3, ))

		# waypoint can be None
		return SampElem(wp_eef_pos=wp_eef_pos, grip_qpos=grip_qpos,
		                delta_yaw=delta_yaw, goal=center)

	@staticmethod
	def _insert_get_state(*args, state, goal_sample: SampElem):
		'''
		get continuous state of related objects
		'''

		prep_info = dict()
		prep_info["wp_eef_pos"] = goal_sample.wp_eef_pos
		prep_info["delta_yaw"] = goal_sample.delta_yaw
		prep_info["grip_qpos"] = goal_sample.grip_qpos
		prep_info["eef_pos"] = state[robot]["eef_pos"]
		prep_info["eef_quat"] = state[robot]["eef_quat"]

		tar_peg = args[0]
		tar_hole = args[1]
		peg_state = state[tar_peg]
		hole_state = state[tar_hole]
		t, d, cos = PegInHoleEnv._compute_orientation(peg_state=peg_state, hole_state=hole_state)

		robot_state_flat = []
		for k, v in state[robot].items():
			robot_state_flat.extend(list(v))

		rel_pos = hole_state["pos"] - peg_state["pos"]

		skill_state = [t, d, cos] + list(rel_pos) + list(peg_state["quat"]) + \
		                list(peg_state["grip_dist"]) + robot_state_flat + list(goal_sample.goal)
		skill_state = np.array(skill_state)

		return skill_state, prep_info

	@staticmethod
	def _insert_get_achieved_goal(*args, state):
		tar_peg = args[0]
		peg_state = state[tar_peg]
		achieved_goal = list(peg_state["pos"])
		achieved_goal = np.array(achieved_goal)
		return achieved_goal

	@staticmethod
	def _insert_reward_fn(*args, state, goal_sample):
		align_mult = 0.5
		# Orientation reward
		tar_peg = args[0]
		tar_hole = args[1]

		peg_state = state[tar_peg]
		hole_state = state[tar_hole]
		task_config = DEFAULT_PEG_IN_HOLE_CONFIG.copy()

		t, d, cos = PegInHoleEnv._compute_orientation(peg_state=peg_state, hole_state=hole_state)
		d_w = task_config['d_weight']
		t_w = task_config['t_weight']
		cos_w = task_config['cos_weight']

		cos_tanh_mult = task_config['cos_tanh_mult']
		d_tanh_mult = task_config['d_tanh_mult']
		t_tanh_mult = task_config['t_tanh_mult']

		cos_dist = 1 - (cos + 1) / 2
		cos_rew = 1 - np.tanh(cos_tanh_mult * cos_dist)
		d_rew = 1 - np.tanh(d_tanh_mult * d)
		t_rew = 1 - np.tanh(t_tanh_mult * np.abs(t))

		scale_by_cos = task_config['scale_by_cos']
		scale_by_d = task_config['scale_by_d']
		if scale_by_cos:
			t_rew *= cos_rew
		if scale_by_d:
			t_rew *= d_rew
		if scale_by_cos:
			d_rew *= cos_rew

		r_align_sum = (cos_w * cos_rew) + (d_w * d_rew) + (t_w * t_rew)
		r_align_norm = r_align_sum / float(d_w + t_w + cos_w) # normalize sum to be between 0 and 1

		r_align = r_align_norm * align_mult
		insert_success = PegInHoleEnv._In_holds(state=state, peg=tar_peg, hole=tar_hole)
		r_insert = insert_success * 0.8

		grasped = state[tar_peg]["grasped"]
		r_fin = 0.
		if PegInHoleEnv._insert_check_success(*args, state=state, goal_sample=goal_sample):
			r_fin = 1.

		total_reward = max(r_align, r_insert, r_fin)
		return total_reward

	@staticmethod
	def _insert_check_success(*args, state, goal_sample):
		tar_peg = args[0]
		tar_hole = args[1]
		insert_success = PegInHoleEnv._In_holds(state=state, peg=tar_peg, hole=tar_hole)
		grasped = state[tar_peg]["grasped"]

		obj_tip = state[args[0]]["tip"]
		grip_pos = state[robot]["eef_pos"]

		return insert_success and not grasped and grip_pos[2] - obj_tip[2] > 0.04

	@staticmethod
	def _compute_orientation(peg_state, hole_state):
		"""
		Helper function to return the relative positions between the hole and the peg.
		In particular, the intersection of the line defined by the peg and the plane
		defined by the hole is computed; the parallel distance, perpendicular distance,
		and angle are returned.

		Returns:
			3-tuple:

				- (float): parallel distance
				- (float): perpendicular distance
				- (float): angle
		"""
		peg_mat = peg_state["mat"]
		peg_mat.shape = (3, 3)
		peg_pos = peg_state["pos"]

		hole_pos = hole_state["pos"]
		hole_mat = hole_state["mat"]
		hole_mat.shape = (3, 3)

		v = peg_mat @ np.array([1, 0, 0]) #np.array([0, 0, 1])

		center = hole_pos #+ hole_mat @ np.array([0.1, 0, 0])

		hole_normal = hole_mat @ np.array([1, 0, 0]) #np.array([0, 0, 1])

		t = (center - peg_pos) @ hole_normal

		d = np.linalg.norm(np.cross(hole_normal, peg_pos - center))
		cos = np.dot(hole_normal, v)

		return (t, d, cos)

	def get_full_state(self):
		obs = (
			self.viewer._get_observations(force_update=True)
			if self.viewer_get_obs
			else self._get_observations(force_update=True)
		)
		full_state = OrderedDict()
		full_state[robot] = OrderedDict(joint_pos=obs["robot0_joint_pos"],
		                                joint_vel=obs["robot0_joint_vel"],
		                                eef_pos=obs["robot0_eef_pos"],
		                                eef_quat=obs["robot0_eef_quat"],
		                                gripper_qpos=obs["robot0_gripper_qpos"],
		                                gripper_qvel=obs["robot0_gripper_qvel"])

		for peg_i, peg_name in self.peg_entity2sensor_name.items():
			peg_state = OrderedDict(pos=obs[f"{peg_name}_pos"],
			                        mat=obs[f"{peg_name}_mat"],
			                        quat=obs[f"{peg_name}_quat"],
			                        tip=obs[f"{peg_name}_tip"],
			                        grasped=obs[f"{peg_name}_grasped"],
			                        grip_dist=obs[f"{peg_name}_grip_dist"])
			full_state[peg_i] = peg_state
		for hole_i, hole_name in self.hole_entity2sensor_name.items():
			hole_state = OrderedDict(pos=obs[f"{hole_name}_pos"],
			                         mat=obs[f"{hole_name}_mat"],
			                         )
			full_state[hole_i] = hole_state

		self.latest_state = full_state.copy()
		return full_state

	def get_operators(self):
		return {self.PickOp.name: self.PickOp,
		        self.InsertOp.name: self.InsertOp,}

	def get_state_predicates(self):
		return [self.IsPeg, self.IsHole, self.HandEmpty,
		        self.Holding, self.Clear, self.In]

	def get_goal_descriptions(self):
		pegs = list(self.peg_entity2sensor_name.keys())
		holes = list(self.hole_entity2sensor_name.keys())
		return [LiteralConjunction([self.In(pegs[0], holes[0]), self.HandEmpty(), self.In(pegs[1], holes[1])]),]

	def reward(self, action):
		return 0.
		# todo define dense reward
		pegs = list(self.peg_entity2sensor_name.keys())
		holes = list(self.hole_entity2sensor_name.keys())
		full_state = self.latest_state
		grasp_peg1 = full_state[pegs[0]]["grasped"]
		grasp_peg2 = full_state[pegs[1]]["grasped"]
		peg1_in_hole1 = PegInHoleEnv._In_holds(full_state, pegs[0], holes[0])
		peg2_in_hole2 = PegInHoleEnv._In_holds(full_state, pegs[1], holes[1])
		if peg1_in_hole1 and peg2_in_hole2:
			return 1.
		if grasp_peg1:
			if peg2_in_hole2:
				return 0.75
			elif peg1_in_hole1:
				return 0.5
			else:
				return 0.25
		if grasp_peg2:
			if peg1_in_hole1:
				return 0.75
			elif peg2_in_hole2:
				return 0.5
			else:
				return 0.25
		return 0.

	def _check_success(self):
		return False
		pegs = list(self.peg_entity2sensor_name.keys())
		holes = list(self.hole_entity2sensor_name.keys())
		full_state = self.latest_state
		peg1_in_hole1 = PegInHoleEnv._In_holds(full_state, pegs[0], holes[0])
		peg2_in_hole2 = PegInHoleEnv._In_holds(full_state, pegs[1], holes[1])
		return peg1_in_hole1 and peg2_in_hole2

	def step(self, action_, is_delta):
		if is_delta:
			assert len(action_) == 5, len(action_)
			action = np.zeros((7, ))
			action[:3] = action_[:3]
			action[5] = action_[3]
			action[6] = action_[4]
		else:
			action = action_

		assert len(action) == 7, action

		self.robots[0].controller.use_delta = is_delta
		_, _, done, info = super().step(action)
		full_state = self.get_full_state()
		reward = self.reward(None)

		return full_state, reward, done, info

	def get_sim_state(self):
		sim_state = self.sim.get_state().flatten()
		return sim_state

	def set_sim_state(self, sim_state):
		for robot in self.robots:
			robot.reset(deterministic=True) # a hack for clearing some cached state
			# set base pos and ori
			# robot._load_controller()
			# robot.controller.update_base_pose(robot.base_pos, robot.base_ori)

		self.sim.set_state_from_flattened(sim_state)
		self.sim.forward()

	def reset(self):
		super(PegInHoleEnv, self).reset()
		for _ in range(10):
			self.step(np.zeros(5, ), is_delta=True)


