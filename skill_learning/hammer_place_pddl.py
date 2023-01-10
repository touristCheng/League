from tools.pddl.structs import *
from tools.pddl.data_structures import SampElem
from pddlgym.structs import Anti

import numpy as np
from collections import OrderedDict, namedtuple
from robosuite_task_zoo.environments.manipulation import HammerPlaceBase
import robosuite.utils.transform_utils as trans

class HammerPlaceEnv(HammerPlaceBase):
	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)

		self.object_type = Type("object")
		self.cabinet_type = Type("cabinet")
		self.any_type = Type("any")
		self.cabinet_type.set_parent_types([self.any_type])
		self.object_type.set_parent_types([self.any_type])

		self.pose_type = ContinuousType("pose")
		self.pose_type.set_sampler(lambda rng: rng.rand(1))

		self.cabinet_entity2sensor_name = OrderedDict()
		for ind, (_, name) in enumerate(self.cabinet_id2sensor_name.items()):
			cabinet_i = self.cabinet_type(f"cabinet{ind}")
			self.cabinet_entity2sensor_name[cabinet_i] = name

		self.object_entity2sensor_name = OrderedDict()
		for ind, (_, name) in enumerate(self.object_id2sensor_name.items()):
			object_i = self.object_type(f"object{ind}")
			self.object_entity2sensor_name[object_i] = name


		self.IsCabinet = Predicate("IsCabinet", 1, holds=self._IsCabinet_holds,
		                       var_types=[self.cabinet_type])

		self.IsObject = Predicate("IsObject", 1, holds=self._IsObject_holds,
		                        var_types=[self.object_type])

		self.HandEmpty = Predicate("HandEmpty", 0, is_action_pred=False, holds=self._HandEmpty_holds,
		                           var_types=[])

		self.Holding = Predicate("Holding", 1, is_action_pred=False, holds=self._Holding_holds,
		                         var_types=[self.object_type])

		self.IsCabinetOpen = Predicate("IsCabinetOpen", 1, is_action_pred=False, holds=self._IsCabinetOpen_holds,
		                               var_types=[self.cabinet_type])

		self.IsCabinetClose = Predicate("IsCabinetClose", 1, is_action_pred=False, holds=self._IsCabinetClose_holds,
		                                   var_types=[self.cabinet_type])

		self.HasFreeSpace = Predicate("HasFreeSpace", 0, is_action_pred=False, holds=self._HasFreeSpace_holds,
		                              var_types=[])

		self.IsCabinetEmpty = Predicate("IsCabinetEmpty", 1, is_action_pred=False, holds=self._IsCabinetEmpty_holds,
		                                var_types=[self.cabinet_type])

		self.OnTable = Predicate("OnTable", 1, is_action_pred=False, holds=self._OnTable_holds,
		                         var_types=[self.object_type])

		self.InCabinet = Predicate("InCabinet", 2, is_action_pred=False, holds=self._InCabinet_holds,
		                           var_types=[self.object_type, self.cabinet_type])

		self.PickHandle = Predicate("PickHandle", 2, is_action_pred=True, sampler=self._pick_sampler,
		                            var_types=[self.cabinet_type, self.pose_type])

		self.PickObject = Predicate("PickObject", 2, is_action_pred=True, sampler=self._pick_sampler,
		                            var_types=[self.object_type, self.pose_type])


		self.Place = Predicate("Place", 2, is_action_pred=True, sampler=self._place_sampler,
		                       var_types=[self.object_type, self.cabinet_type,])

		self.Open = Predicate("Open", 1, is_action_pred=True, sampler=self._open_sampler,
		                      var_types=[self.cabinet_type])

		self.Close = Predicate("Close", 1, is_action_pred=True, sampler=self._close_sampler,
		                       var_types=[self.cabinet_type])

		self.PickObjectOp = make_operator(action=self.PickObject("?object", "?pose"),
		                                  trainable=True,
		                                  preconds=[self.HandEmpty(), self.OnTable("?object")],
		                                  effects=[Anti(self.HandEmpty()), Anti(self.OnTable("?object")),
		                                           self.Holding("?object")],
		                                  model=None,
		                                  skill_info=dict(reward_fn=self._pick_reward_fn,
		                                                  get_state=self._pick_get_state,
		                                                  get_achieved_goal=self._pick_get_achieved_goal,
		                                                  check_success=self._pick_check_success,
		                                                  force_grip_cmd=None,
		                                                  action_dim=5,
		                                                  obs_dim=38
		                                                  )
		                                  )

		self.PlaceOp = make_operator(action=self.Place("?object", "?cabinet"),
		                             trainable=True,
		                             preconds=[self.Holding("?object"), self.IsObject("?object"),
		                                       self.IsCabinet("?cabinet"), self.IsCabinetEmpty("?cabinet"),
		                                       self.IsCabinetOpen("?cabinet")],
		                             effects=[Anti(self.Holding("?object")), Anti(self.IsCabinetEmpty("?cabinet")),
		                                      self.InCabinet("?object", "?cabinet"), self.HandEmpty()],
		                             model=None,
		                             skill_info=dict(reward_fn=self._place_reward_fn,
		                                             get_state=self._place_get_state,
		                                             get_achieved_goal=self._place_get_achieved_goal,
		                                             check_success=self._place_check_success,
		                                             force_grip_cmd=None,
		                                             action_dim=5,
		                                             obs_dim=38
		                                             )
		                             )

		self.OpenOp = make_operator(action=self.Open("?cabinet"),
		                            trainable=True,
		                            preconds=[self.HasFreeSpace(), self.IsCabinetClose("?cabinet"), self.HandEmpty()],
		                            effects=[Anti(self.HasFreeSpace()), Anti(self.IsCabinetClose("?cabinet")),
		                                     self.IsCabinetOpen("?cabinet")],
		                            model=None,
		                            skill_info=dict(reward_fn=self._open_reward_fn,
		                                            get_state=self._open_get_state,
		                                            get_achieved_goal=self._open_get_achieved_goal,
		                                            check_success=self._open_check_success,
		                                            force_grip_cmd=None,
		                                            action_dim=5,
		                                            obs_dim=31
		                                            )
		                            )

		self.CloseOp = make_operator(action=self.Close("?cabinet"),
		                             trainable=True,
		                             preconds=[self.IsCabinetOpen("?cabinet"), self.HandEmpty()],
		                             effects=[Anti(self.IsCabinetOpen("?cabinet")), self.HasFreeSpace(),
		                                      self.IsCabinetClose("?cabinet")],
		                             model=None,
		                             skill_info=dict(reward_fn=self._close_reward_fn,
		                                             get_state=self._close_get_state,
		                                             get_achieved_goal=self._close_get_achieved_goal,
		                                             check_success=self._close_check_success,
		                                             force_grip_cmd=None,
		                                             action_dim=5,
		                                             obs_dim=31
		                                             )
		                             )


	@staticmethod
	def _IsCabinet_holds(state, cabinet):
		return cabinet in state and cabinet.var_type == "cabinet"

	@staticmethod
	def _IsObject_holds(state, obj):
		return obj in state and obj.var_type == "object"

	@staticmethod
	def _HandEmpty_holds(state):
		for obj in state:
			if obj.var_type == "object" and state[obj]["grasped"]:
				return False
			if obj.var_type == "cabinet" and state[obj]["grasped"]:
				return False
		return True

	@staticmethod
	def _Holding_holds(state, obj):
		holding = False
		if obj.var_type == "object" and state[obj]["grasped"]:
			holding = True
		return holding

	@staticmethod
	def _OnTable_holds(state, obj):
		return obj.var_type == "object" and state[obj]["on_table"]

	@staticmethod
	def _InCabinet_holds(state, obj, cabinet):
		return obj.var_type == "object" and state[obj]["in_cabinet"][cabinet]

	@staticmethod
	def _IsCabinetOpen_holds(state, cabinet):
		return cabinet.var_type == "cabinet" and state[cabinet]["joint_qpos"] <= -0.11

	@staticmethod
	def _IsCabinetClose_holds(state, cabinet):
		return cabinet.var_type == "cabinet" and state[cabinet]["joint_qpos"] > -0.02

	@staticmethod
	def _HasFreeSpace_holds(state):
		for obj in state:
			if obj.var_type == "cabinet" and state[obj]["joint_qpos"] <= -0.02:
				return False
		return True

	@staticmethod
	def _IsCabinetEmpty_holds(state, cabinet):
		for obj in state:
			if obj.var_type == "object" and state[obj]["in_cabinet"][cabinet]:
					return False
		return True

	@staticmethod
	def _pick_sampler(*args, state, rng):
		tar_obj = args[0]

		pose_sampler = args[1].var_type.sample
		offset = pose_sampler(rng).value

		tip_pos = state[tar_obj]["tip"]
		eef_yaw = 0
		# todo calc rotation

		wp_ee_pos = tip_pos + np.array([0, 0, 0.04])
		# grip_qpos = state[robot]["gripper_qpos"]
		grip_qpos = -1

		cur_pos = state[tar_obj]["tip"]
		goal = cur_pos + np.array([0, 0, 0.04])

		# waypoint can be None
		return SampElem(wp_eef_pos=wp_ee_pos, delta_yaw=eef_yaw,
		                grip_qpos=grip_qpos, goal=goal)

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

		obj_state = state[args[0]]

		skill_state = list(obj_state["tip"]) + list(obj_state["grip_dist"]) + \
		              list(obj_state["quat"]) + robot_state_flat + list(goal_sample.goal)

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
		if HammerPlaceEnv._pick_check_success(*args, state=state, goal_sample=goal_sample):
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
		achieved_goal = HammerPlaceEnv._pick_get_achieved_goal(*args, state=state)
		desired_goal = goal_sample.goal
		assert len(achieved_goal) == len(desired_goal)
		# check_xy = np.linalg.norm(achieved_goal[:2]-desired_goal[:2]) < 0.005
		check_z = (achieved_goal[2] - desired_goal[2]) >= 0

		tar_obj_state = state[args[0]]
		grasped = tar_obj_state["grasped"]
		return check_z and grasped

	@staticmethod
	def _place_sampler(*args, state, rng):
		tar_object = args[0]
		tar_cabinet = args[1]

		place_site = state[tar_cabinet]["place"]
		eef_yaw = 0
		# todo calc rotation

		wp_ee_pos = place_site + np.array([0, 0, 0.04])
		eef_quat = state[robot]["eef_quat"]
		grip_qpos = state[robot]["gripper_qpos"]
		grip_qpos = 1
		goal=np.array([1.])

		# waypoint can be None
		return SampElem(wp_eef_pos=wp_ee_pos, delta_yaw=eef_yaw,
		                grip_qpos=grip_qpos, goal=goal)

	@staticmethod
	def _place_get_state(*args, state, goal_sample):
		prep_info = dict()
		prep_info["wp_eef_pos"] = goal_sample.wp_eef_pos
		prep_info["delta_yaw"] = goal_sample.delta_yaw
		prep_info["grip_qpos"] = goal_sample.grip_qpos
		prep_info["eef_pos"] = state[robot]["eef_pos"]
		prep_info["eef_quat"] = state[robot]["eef_quat"]

		robot_state_flat = []
		for k, v in state[robot].items():
			robot_state_flat.extend(list(v))

		object_state = state[args[0]]
		cabinet_state = state[args[1]]

		skill_state = list(object_state["quat"]) + \
					  list(cabinet_state["quat"]) + \
					  list(cabinet_state["grip_to_place"]) + \
					  [cabinet_state["joint_qpos"]] + \
		              robot_state_flat + list(goal_sample.goal)
		skill_state = np.array(skill_state)

		return skill_state, prep_info

	@staticmethod
	def _place_reward_fn(*args, state, goal_sample):
		place_pos = state[args[1]]["place"]
		obj_pos = state[args[0]]["tip"]

		horiz_dist = np.linalg.norm(obj_pos[:2] - place_pos[:2])
		r_reach = (1 - np.tanh(10.0 * horiz_dist)) * 0.5

		r_fin = 0.
		if HammerPlaceEnv._place_check_success(*args, state=state, goal_sample=goal_sample):
			r_fin = 1.

		return r_fin

	@staticmethod
	def _place_get_achieved_goal(*args, state):
		tar_object = args[0]
		tar_cabinet = args[1]
		achieved = np.array([state[tar_object]["in_cabinet"][tar_cabinet]])
		return achieved

	@staticmethod
	def _place_check_success(*args, state, goal_sample):
		# achieved_goal = HammerPlaceEnv._place_get_achieved_goal(*args, state=state)
		# desired_goal = goal_sample.goal
		# assert len(achieved_goal) == len(desired_goal)
		is_open = HammerPlaceEnv._IsCabinetOpen_holds(state=state, cabinet=args[1])
		is_in = HammerPlaceEnv._InCabinet_holds(state=state, obj=args[0], cabinet=args[1])
		grasped = state[args[0]]["grasped"]

		obj_tip = state[args[0]]["tip"]
		grip_pos = state[robot]["eef_pos"]

		return is_in and is_open and not grasped and grip_pos[2] - obj_tip[2] > 0.04

	@staticmethod
	def _open_sampler(*args, state, rng):
		tar_obj = args[0]

		tip_pos = state[tar_obj]["tip"]
		eef_yaw = 0
		# todo calc rotation

		wp_ee_pos = tip_pos + np.array([0, 0, 0.04])
		eef_quat = state[robot]["eef_quat"]
		grip_qpos = state[robot]["gripper_qpos"]
		grip_qpos = -1

		# goal = np.array([-0.12])
		goal = np.array([-0.14])
		return SampElem(wp_eef_pos=wp_ee_pos, delta_yaw=eef_yaw,
		                grip_qpos=grip_qpos, goal=goal)

	@staticmethod
	def _open_get_state(*args, state, goal_sample):

		prep_info = dict()
		prep_info["wp_eef_pos"] = goal_sample.wp_eef_pos
		prep_info["delta_yaw"] = goal_sample.delta_yaw
		prep_info["grip_qpos"] = goal_sample.grip_qpos
		prep_info["eef_pos"] = state[robot]["eef_pos"]
		prep_info["eef_quat"] = state[robot]["eef_quat"]

		obj_state = state[args[0]]
		robot_state_flat = []
		for k, v in state[robot].items():
			robot_state_flat.extend(list(v))

		skill_state = list(obj_state["quat"]) + [obj_state["joint_qpos"]] \
		              + robot_state_flat + list(goal_sample.goal)
		skill_state = np.array(skill_state)
		return skill_state, prep_info

	@staticmethod
	def _open_reward_fn(*args, state, goal_sample):
		tar_obj_state = state[args[0]]
		grip_to_handle = tar_obj_state["grip_to_handle"]
		joint_qpos = tar_obj_state["joint_qpos"]
		grasp_handle = tar_obj_state["grasped"]
		goal = float(goal_sample.goal)
		joint_diff = abs(goal - joint_qpos)

		r_reach = (1 - np.tanh(10.0 * np.linalg.norm(grip_to_handle))) * 0.25
		r_grasp = grasp_handle * 0.05 + r_reach
		r_open = (1 - np.tanh(10.0 * joint_diff)) * 0.55 + r_grasp

		r_fin = 0.
		if HammerPlaceEnv._open_check_success(*args, state=state, goal_sample=goal_sample):
			r_fin = 1.

		return max(r_reach, r_grasp, r_open, r_fin)

	@staticmethod
	def _open_get_achieved_goal(*args, state):
		cur_joint_qpos = np.array([state[args[0]]["joint_qpos"]])
		return cur_joint_qpos

	@staticmethod
	def _open_check_success(*args, state, goal_sample):
		achieved_goal = HammerPlaceEnv._open_get_achieved_goal(*args, state=state)
		desired_goal = goal_sample.goal
		grasped = state[args[0]]["grasped"]

		cabinet_tip = state[args[0]]["tip"]
		grip_pos = state[robot]["eef_pos"]

		return np.allclose(achieved_goal, desired_goal, atol=0.005) and\
		       not grasped and grip_pos[2] - cabinet_tip[2] > 0.04

	@staticmethod
	def _close_sampler(*args, state, rng):
		tar_obj = args[0]

		tip_pos = state[tar_obj]["tip"]
		eef_yaw = 0
		# todo calc rotation

		wp_ee_pos = tip_pos + np.array([0, 0, 0.04])
		eef_quat = state[robot]["eef_quat"]
		grip_qpos = state[robot]["gripper_qpos"]
		grip_qpos = -1

		goal = np.array([0])
		return SampElem(wp_eef_pos=wp_ee_pos, delta_yaw=eef_yaw,
		                grip_qpos=grip_qpos, goal=goal)

	@staticmethod
	def _close_get_state(*args, state, goal_sample):
		prep_info = dict()
		prep_info["wp_eef_pos"] = goal_sample.wp_eef_pos
		prep_info["delta_yaw"] = goal_sample.delta_yaw
		prep_info["grip_qpos"] = goal_sample.grip_qpos
		prep_info["eef_pos"] = state[robot]["eef_pos"]
		prep_info["eef_quat"] = state[robot]["eef_quat"]

		obj_state = state[args[0]]
		robot_state_flat = []
		for k, v in state[robot].items():
			robot_state_flat.extend(list(v))

		skill_state = list(obj_state["quat"]) + [obj_state["joint_qpos"]] \
		              + robot_state_flat + list(goal_sample.goal)
		skill_state = np.array(skill_state)
		return skill_state, prep_info

	@staticmethod
	def _close_reward_fn(*args, state, goal_sample):
		tar_obj_state = state[args[0]]
		grip_to_handle = tar_obj_state["grip_to_handle"]
		joint_qpos = tar_obj_state["joint_qpos"]
		grasp_handle = tar_obj_state["grasped"]
		goal = float(goal_sample.goal)
		joint_diff = abs(goal - joint_qpos)

		r_reach = (1 - np.tanh(10.0 * np.linalg.norm(grip_to_handle))) * 0.25
		r_grasp = grasp_handle * 0.05 + r_reach
		r_close = (1 - np.tanh(10.0 * joint_diff)) * 0.55 + r_grasp

		r_fin = 0.
		if HammerPlaceEnv._close_check_success(*args, state=state, goal_sample=goal_sample):
			r_fin = 1.
		return max(r_reach, r_grasp, r_close, r_fin)

	@staticmethod
	def _close_get_achieved_goal(*args, state):
		cur_joint_qpos = np.array([state[args[0]]["joint_qpos"]])
		return cur_joint_qpos

	@staticmethod
	def _close_check_success(*args, state, goal_sample):
		achieved_goal = HammerPlaceEnv._open_get_achieved_goal(*args, state=state)
		desired_goal = goal_sample.goal
		grasped = state[args[0]]["grasped"]

		cabinet_tip = state[args[0]]["tip"]
		grip_pos = state[robot]["eef_pos"]

		return np.allclose(achieved_goal, desired_goal, atol=0.005) and\
		       not grasped and grip_pos[2] - cabinet_tip[2] > 0.04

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

		for object_i, object_name in self.object_entity2sensor_name.items():
			in_cabinet = dict()
			for cabinet_i, cabinet_name in self.cabinet_entity2sensor_name.items():
				in_cabinet_info = obs[f"{object_name}_in_cabinet"]
				if not isinstance(in_cabinet_info, dict):
					in_cabinet_info = in_cabinet_info.item()
				in_cabinet[cabinet_i] = in_cabinet_info[cabinet_name]

			object_state = OrderedDict(quat=obs[f"{object_name}_quat"],
			                           tip=obs[f"{object_name}_tip"],
			                           grasped=obs[f"{object_name}_grasped"],
			                           grip_dist=obs[f"{object_name}_grip_dist"],
			                           on_table=obs[f"{object_name}_on_table"],
			                           in_cabinet=in_cabinet)
			full_state[object_i] = object_state


		for cabinet_i, cabinet_name in self.cabinet_entity2sensor_name.items():
			cabinet_state = OrderedDict(quat=obs[f"{cabinet_name}_quat"],
			                            tip=obs[f"{cabinet_name}_tip"],
			                            place=obs[f"{cabinet_name}_place"],
			                            joint_qpos=obs[f"{cabinet_name}_joint_qpos"],
			                            grasped=obs[f"{cabinet_name}_grasped"],
			                            grip_to_handle=obs[f"{cabinet_name}_grip_to_handle"],
			                            grip_to_place=obs[f"{cabinet_name}_grip_to_place"]
			                            )
			full_state[cabinet_i] = cabinet_state

			# print(cabinet_name, obs[f"{cabinet_name}_joint_qpos"])

		self.latest_state = full_state.copy()
		return full_state

	def get_operators(self):
		return {self.PickObjectOp.name: self.PickObjectOp,
		        self.PlaceOp.name: self.PlaceOp,
		        self.OpenOp.name: self.OpenOp,
		        self.CloseOp.name: self.CloseOp}

	def get_state_predicates(self):
		return [self.IsCabinet, self.IsObject, self.HandEmpty,
		        self.Holding, self.OnTable, self.InCabinet, self.HasFreeSpace,
		        self.IsCabinetOpen, self.IsCabinetClose, self.IsCabinetEmpty]

	def get_goal_descriptions(self):
		objects = list(self.object_entity2sensor_name.keys())
		cabinets = list(self.cabinet_entity2sensor_name.keys())

		return [LiteralConjunction([self.InCabinet(objects[0], cabinets[0]),
		                            self.IsCabinetClose(cabinets[0]),
		                            self.InCabinet(objects[1], cabinets[1]),
		                            self.IsCabinetClose(cabinets[1])]
		                           ),
		        ]

	def reward(self, action):
		# todo define dense reward
		return 0.

	def _check_success(self):
		return False

	def step(self, action_, is_delta):
		if is_delta:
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
		super(HammerPlaceBase, self).reset()
		for _ in range(10):
			self.step(np.zeros(5, ), is_delta=True)