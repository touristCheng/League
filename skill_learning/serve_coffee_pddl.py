from tools.pddl.structs import *
from tools.pddl.data_structures import SampElem
from pddlgym.structs import Anti

import numpy as np
from collections import OrderedDict, namedtuple
from robosuite_task_zoo.environments.manipulation import ServeCoffeeBase
import robosuite.utils.transform_utils as trans

class ServeCoffeeEnv(ServeCoffeeBase):
	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)

		self.pod_type = Type("pod")
		self.cabinet_type = Type("cabinet")
		self.machine_type = Type("machine")

		self.pose_type = ContinuousType("pose")
		self.pose_type.set_sampler(lambda rng: rng.rand(1))

		self.cabinet_entity = self.cabinet_type("cabinet0")
		self.machine_entity = self.machine_type("machine0")
		self.pod_entity = self.pod_type("pod0")
		self.entity2sensor_name = {self.cabinet_entity: self.cabinet_id2sensor_name[self.cabinet_object_id],
		                           self.machine_entity: self.coffee_machine_id2sensor_name[self.coffee_machine_id],
		                           self.pod_entity: self.pod_id2sensor_name[self.pod_id]}

		self.IsCabinet = Predicate("IsCabinet", 1, holds=self._IsCabinet_holds,
		                           var_types=[self.cabinet_type])

		self.IsPod = Predicate("IsObject", 1, holds=self._IsPod_holds,
		                       var_types=[self.pod_type])

		self.IsMachine = Predicate("IsMachine", 1, holds=self._IsMachine_holds,
		                           var_types=[self.machine_type])

		self.HandEmpty = Predicate("HandEmpty", 0, holds=self._HandEmpty_holds,
		                           var_types=[])

		self.Holding = Predicate("Holding", 1, holds=self._Holding_holds,
		                         var_types=[self.pod_type])

		self.IsCabinetOpen = Predicate("IsCabinetOpen", 1, holds=self._IsCabinetOpen_holds,
		                               var_types=[self.cabinet_type])

		self.IsCabinetClose = Predicate("IsCabinetClose", 1, holds=self._IsCabinetClose_holds,
		                                var_types=[self.cabinet_type])

		self.IsLidOpen = Predicate("IsLidOpen", 1, holds=self._IsLidOpen_holds,
		                           var_types=[self.machine_type])

		self.IsLidClose = Predicate("IsLidClose", 1, holds=self._IsLidClose_holds,
		                            var_types=[self.machine_type])

		self.In = Predicate("In", 2, holds=self._In_holds,
		                    var_types=[self.pod_type, self.machine_type])

		self.OpenCabinet = Predicate("OpenCabinet", 1, is_action_pred=True, sampler=self._open_cabinet_sampler,
		                             var_types=[self.cabinet_type])

		self.CloseCabinet = Predicate("CloseCabinet", 1, is_action_pred=True, sampler=self._close_cabinet_sampler,
		                              var_types=[self.cabinet_type])

		self.PickFrom = Predicate("PickFrom", 2, is_action_pred=True, sampler=self._pick_sampler,
		                      var_types=[self.pod_type, self.cabinet_type])

		self.Insert = Predicate("Insert", 2, is_action_pred=True, sampler=self._insert_sampler,
		                        var_types=[self.pod_type, self.machine_type])

		self.OpenLid = Predicate("OpenLid", 1, is_action_pred=True, sampler=self._open_lid_sampler,
		                         var_types=[self.machine_type])

		self.CloseLid = Predicate("CloseLid", 1, is_action_pred=True, sampler=self._close_lid_sampler,
		                          var_types=[self.machine_type])

		self.PickFromOp = make_operator(action=self.PickFrom("?object", "?cabinet"),
		                                trainable=True,
		                                preconds=[self.HandEmpty(), self.IsCabinetOpen("?cabinet"),
		                                          self.IsPod("?object"), self.IsCabinet("?cabinet")],
		                                effects=[Anti(self.HandEmpty()), self.Holding("?object")],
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

		self.OpenCabinetOp = make_operator(action=self.OpenCabinet("?cabinet"),
		                                   trainable=True,
		                                   preconds=[self.IsCabinet("?cabinet"), self.IsCabinetClose("?cabinet"),
		                                             self.HandEmpty()],
		                                   effects=[Anti(self.IsCabinetClose("?cabinet")),
		                                            self.IsCabinetOpen("?cabinet")],
		                                   model=None,
		                                   skill_info=dict(reward_fn=self._open_cabinet_reward_fn,
		                                                   get_state=self._open_cabinet_get_state,
		                                                   get_achieved_goal=self._open_cabinet_get_achieved_goal,
		                                                   check_success=self._open_cabinet_check_success,
		                                                   force_grip_cmd=None,
		                                                   action_dim=5,
		                                                   obs_dim=31
		                                                   )
		                                   )

		self.CloseCabinetOp = make_operator(action=self.CloseCabinet("?cabinet"),
		                             trainable=True,
		                             preconds=[self.IsCabinet("?cabinet"), self.IsCabinetOpen("?cabinet"),
		                                       self.HandEmpty()],
		                             effects=[Anti(self.IsCabinetOpen("?cabinet")),
		                                      self.IsCabinetClose("?cabinet")],
		                             model=None,
		                             skill_info=dict(reward_fn=self._close_cabinet_reward_fn,
		                                             get_state=self._close_cabinet_get_state,
		                                             get_achieved_goal=self._close_cabinet_get_achieved_goal,
		                                             check_success=self._close_cabinet_check_success,
		                                             force_grip_cmd=None,
		                                             action_dim=5,
		                                             obs_dim=31
		                                             )
		                             )

		self.InsertOp = make_operator(action=self.Insert("?object", "?machine"),
		                              trainable=True,
		                              preconds=[self.Holding("?object"), self.IsLidOpen("?machine"),
		                                        self.IsPod("?object"), self.IsMachine("?machine")],
		                              effects=[Anti(self.Holding("?object")), self.In("?object", "?machine"),
		                                       self.HandEmpty()],
		                              model=None,
		                              skill_info=dict(reward_fn=self._insert_reward_fn,
		                                              get_state=self._insert_get_state,
		                                              get_achieved_goal=self._insert_get_achieved_goal,
		                                              check_success=self._insert_check_success,
		                                              force_grip_cmd=None,
		                                              action_dim=5,
		                                              obs_dim=38
		                                              )
		                              )

		self.OpenLidOp = make_operator(action=self.OpenLid("?machine"),
		                               trainable=True,
		                               preconds=[self.IsMachine("?machine"), self.IsLidClose("?machine"),
		                                         self.HandEmpty()],
		                               effects=[Anti(self.IsLidClose("?machine")),
		                                        self.IsLidOpen("?machine")],
		                               model=None,
		                               skill_info=dict(reward_fn=self._open_lid_reward_fn,
	                                                   get_state=self._open_lid_get_state,
	                                                   get_achieved_goal=self._open_lid_get_achieved_goal,
	                                                   check_success=self._open_lid_check_success,
	                                                   force_grip_cmd=None,
	                                                   action_dim=5,
	                                                   obs_dim=37
	                                                   )
		                               )

		self.CloseLidOp = make_operator(action=self.CloseLid("?machine"),
		                                trainable=True,
		                                preconds=[self.IsMachine("?machine"), self.IsLidOpen("?machine"),
		                                          self.HandEmpty()],
		                                effects=[Anti(self.IsLidOpen("?machine")),
		                                         self.IsLidClose("?machine")],
	                                    model=None,
	                                    skill_info=dict(reward_fn=self._close_lid_reward_fn,
	                                                    get_state=self._close_lid_get_state,
	                                                    get_achieved_goal=self._close_lid_get_achieved_goal,
	                                                    check_success=self._close_lid_check_success,
	                                                    force_grip_cmd=None,
	                                                    action_dim=5,
	                                                    obs_dim=37
	                                                    )
		                                )

	@staticmethod
	def _IsCabinet_holds(state, cabinet):
		return cabinet in state and cabinet.var_type == "cabinet"

	@staticmethod
	def _IsPod_holds(state, pod):
		return pod in state and pod.var_type == "pod"

	@staticmethod
	def _IsMachine_holds(state, machine):
		return machine in state and machine.var_type == "machine"

	@staticmethod
	def _HandEmpty_holds(state):
		for obj in state:
			if obj.var_type == "pod" and state[obj]["grasped"]:
				return False
			if obj.var_type == "cabinet" and state[obj]["grasped"]:
				return False
			if obj.var_type == "machine" and state[obj]["grasped"]:
				return False
		return True

	@staticmethod
	def _Holding_holds(state, obj):
		holding = False
		if obj.var_type == "pod" and state[obj]["grasped"]:
			holding = True
		return holding

	@staticmethod
	def _IsCabinetOpen_holds(state, cabinet):
		return cabinet.var_type == "cabinet" and state[cabinet]["joint_qpos"] <= -0.11

	@staticmethod
	def _IsCabinetClose_holds(state, cabinet):
		return cabinet.var_type == "cabinet" and state[cabinet]["joint_qpos"] > -0.02

	@staticmethod
	def _IsLidOpen_holds(state, machine):
		# the angle is larger than 100
		thresh = 90. / 180. * np.pi
		return machine.var_type == "machine" and state[machine]["hinge_angle"] >= thresh

	@staticmethod
	def _IsLidClose_holds(state, machine):
		# the angle is less than 20
		thresh = 30. / 180. * np.pi
		return machine.var_type == "machine" and state[machine]["hinge_angle"] < thresh

	@staticmethod
	def _In_holds(state, pod, machine):
		pod_state = state[pod]
		machine_state = state[machine]

		pod_pos = pod_state["tip"]
		pod_size = pod_state["size"]

		lid_pos = machine_state["lid_pos"]
		lid_size = machine_state["lid_size"]
		holder_pos = machine_state["holder_pos"]
		holder_size = machine_state["holder_size"]

		check_xy = True
		check_z = True

		xy_diff = np.linalg.norm(pod_pos[:2] - holder_pos[:2])
		r_diff = holder_size[0] - pod_size[0]
		if xy_diff > r_diff:
			check_xy = False

		z_lim_low = holder_pos[2] - holder_size[2]
		z_lim_high = lid_pos[2] - lid_size[2]

		if pod_pos[2] - pod_size[2] < z_lim_low or pod_pos[2] + pod_size[2] > z_lim_high:
			check_z = False

		return check_xy and check_z

	@staticmethod
	def _pick_sampler(*args, state, rng):
		tar_obj = args[0]

		# pose_sampler = args[1].var_type.sample
		# offset = pose_sampler(rng).value

		tip_pos = state[tar_obj]["tip"]
		eef_yaw = 0
		# todo calc rotation

		wp_ee_pos = tip_pos + np.array([0, 0, 0.04])

		eef_quat = state[robot]["eef_quat"]
		grip_qpos = state[robot]["gripper_qpos"]
		grip_qpos = -1

		cur_pos = state[tar_obj]["tip"]
		goal = cur_pos + np.array([0, 0, 0.04])

		# waypoint can be None
		return SampElem(wp_eef_pos=wp_ee_pos, grip_qpos=grip_qpos,
		                delta_yaw=eef_yaw, goal=goal)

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
		tar_obj_state = state[args[0]]
		top_site = tar_obj_state["top_site"]
		def grip_rew():
			h_dist = abs(tar_obj_state["grip_dist"][2])
			gp_reward = 0.
			qpos = state[robot]["gripper_qpos"]
			gp_dist = abs(qpos[0] - qpos[1])
			h_th = top_site[2]
			if h_dist < h_th:
				gp_reward = (1 - np.tanh(10.0 * gp_dist))
			return gp_reward

		reward = 0.0
		if ServeCoffeeEnv._pick_check_success(*args, state=state, goal_sample=goal_sample):
			reward = 2.5
		else:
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
		achieved_goal = ServeCoffeeEnv._pick_get_achieved_goal(*args, state=state)
		desired_goal = goal_sample.goal
		assert len(achieved_goal) == len(desired_goal)
		# check_xy = np.linalg.norm(achieved_goal[:2]-desired_goal[:2]) < 0.005
		check_z = (achieved_goal[2] - desired_goal[2]) >= 0

		tar_obj_state = state[args[0]]
		grasped = tar_obj_state["grasped"]
		return check_z and grasped

	@staticmethod
	def _open_cabinet_sampler(*args, state, rng):
		tar_obj = args[0]

		tip_pos = state[tar_obj]["tip"]
		eef_yaw = 0
		# todo calc rotation

		wp_ee_pos = tip_pos + np.array([0, 0, 0.04])
		eef_quat = state[robot]["eef_quat"]
		grip_qpos = state[robot]["gripper_qpos"]
		grip_qpos = -1
		goal = np.array([-0.14])

		return SampElem(wp_eef_pos=wp_ee_pos, grip_qpos=grip_qpos,
		                delta_yaw=eef_yaw, goal=goal)

	@staticmethod
	def _open_cabinet_get_state(*args, state, goal_sample):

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
	def _open_cabinet_reward_fn(*args, state, goal_sample):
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
		if ServeCoffeeEnv._open_cabinet_check_success(*args, state=state, goal_sample=goal_sample):
			r_fin = 1.

		return max(r_reach, r_grasp, r_open, r_fin)

	@staticmethod
	def _open_cabinet_get_achieved_goal(*args, state):
		cur_joint_qpos = np.array([state[args[0]]["joint_qpos"]])
		return cur_joint_qpos

	@staticmethod
	def _open_cabinet_check_success(*args, state, goal_sample):
		achieved_goal = ServeCoffeeEnv._open_cabinet_get_achieved_goal(*args, state=state)
		desired_goal = goal_sample.goal
		grasped = state[args[0]]["grasped"]

		cabinet_tip = state[args[0]]["tip"]
		grip_pos = state[robot]["eef_pos"]

		return np.allclose(achieved_goal, desired_goal, atol=0.005) and\
		       not grasped and grip_pos[2] - cabinet_tip[2] > 0.04

	@staticmethod
	def _close_cabinet_sampler(*args, state, rng):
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
	def _close_cabinet_get_state(*args, state, goal_sample):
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
	def _close_cabinet_reward_fn(*args, state, goal_sample):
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
		if ServeCoffeeEnv._close_cabinet_check_success(*args, state=state, goal_sample=goal_sample):
			r_fin = 1.

		return max(r_reach, r_grasp, r_close, r_fin)

	@staticmethod
	def _close_cabinet_get_achieved_goal(*args, state):
		cur_joint_qpos = np.array([state[args[0]]["joint_qpos"]])
		return cur_joint_qpos

	@staticmethod
	def _close_cabinet_check_success(*args, state, goal_sample):
		achieved_goal = ServeCoffeeEnv._close_cabinet_get_achieved_goal(*args, state=state)
		desired_goal = goal_sample.goal
		grasped = state[args[0]]["grasped"]

		cabinet_tip = state[args[0]]["tip"]
		grip_pos = state[robot]["eef_pos"]

		return np.allclose(achieved_goal, desired_goal, atol=0.005) and\
		       not grasped and grip_pos[2] - cabinet_tip[2] > 0.04

	@staticmethod
	def _insert_sampler(*args, state, rng):
		pod_state = state[args[0]]
		machine_state = state[args[1]]

		holder_pos = machine_state["holder_pos"]
		holder_size = machine_state["holder_size"]

		pod_size = pod_state["size"]

		wp_pos = machine_state["holder_pos"] + np.array([0, 0, 0.04])

		# eef_mat = trans.quat2mat(state[robot]["eef_quat"])
		# eef_euler = trans.mat2euler(eef_mat, "sxyz")
		# eef_yaw = eef_euler[2]

		eef_quat = state[robot]["eef_quat"]
		grip_qpos = state[robot]["gripper_qpos"]
		grip_qpos = 1

		tar_z = holder_pos[2] - holder_size[2] + pod_size[2]
		center = np.array([holder_pos[0], holder_pos[1], tar_z])

		# waypoint can be None
		return SampElem(wp_eef_pos=wp_pos, delta_yaw=0,
		                grip_qpos=grip_qpos, goal=center)

	@staticmethod
	def _insert_get_state(*args, state, goal_sample):
		pod_state = state[args[0]]
		machine_state = state[args[1]]

		prep_info = dict()
		prep_info["wp_eef_pos"] = goal_sample.wp_eef_pos
		prep_info["delta_yaw"] = goal_sample.delta_yaw
		prep_info["grip_qpos"] = goal_sample.grip_qpos
		prep_info["eef_pos"] = state[robot]["eef_pos"]
		prep_info["eef_quat"] = state[robot]["eef_quat"]

		robot_state_flat = []
		for k, v in state[robot].items():
			robot_state_flat.extend(list(v))

		rel_pos = machine_state["holder_pos"] - pod_state["tip"]

		skill_state = list(rel_pos) + list(pod_state["quat"]) + \
		              list(pod_state["grip_dist"]) + robot_state_flat + list(goal_sample.goal)
		skill_state = np.array(skill_state)

		return skill_state, prep_info

	@staticmethod
	def _insert_reward_fn(*args, state, goal_sample):
		pod_state = state[args[0]]
		machine_state = state[args[1]]
		pod_pos = pod_state["tip"]
		holder_pos = machine_state["holder_pos"]

		horiz_dist = np.linalg.norm(pod_pos[:2] - holder_pos[:2])
		r_reach = (1 - np.tanh(10.0 * horiz_dist)) * 0.5

		r_fin = 0.
		if ServeCoffeeEnv._insert_check_success(*args, state=state, goal_sample=goal_sample):
			r_fin = 1.

		return max(r_reach, r_fin)

	@staticmethod
	def _insert_get_achieved_goal(*args, state):
		pod_pos = state[args[0]]["tip"]
		return pod_pos

	@staticmethod
	def _insert_check_success(*args, state, goal_sample):
		pod = args[0]
		machine = args[1]
		insert_success = ServeCoffeeEnv._In_holds(state=state, pod=pod, machine=machine)
		grasped = state[pod]["grasped"]

		obj_tip = state[args[0]]["tip"]
		grip_pos = state[robot]["eef_pos"]

		return insert_success and not grasped and grip_pos[2] - obj_tip[2] > 0.04

	@staticmethod
	def _open_lid_sampler(*args, state, rng):
		machine_state = state[args[0]]

		lid_pos = machine_state["lid_pos"]
		eef_yaw = 0
		# todo calc rotation

		wp_ee_pos = lid_pos + np.array([0, 0, 0.04])
		eef_quat = state[robot]["eef_quat"]

		grip_qpos = state[robot]["gripper_qpos"]
		grip_qpos = -1

		tar_hinge_angle = 120. / 180. * np.pi
		goal = np.array([tar_hinge_angle])

		return SampElem(wp_eef_pos=wp_ee_pos, delta_yaw=eef_yaw,
		                grip_qpos=grip_qpos, goal=goal)

	@staticmethod
	def _open_lid_get_state(*args, state, goal_sample):

		prep_info = dict()
		prep_info["wp_eef_pos"] = goal_sample.wp_eef_pos
		prep_info["delta_yaw"] = goal_sample.delta_yaw
		prep_info["grip_qpos"] = goal_sample.grip_qpos
		prep_info["eef_pos"] = state[robot]["eef_pos"]
		prep_info["eef_quat"] = state[robot]["eef_quat"]

		machine_state = state[args[0]]
		robot_state_flat = []
		for k, v in state[robot].items():
			robot_state_flat.extend(list(v))

		skill_state = list(machine_state["quat"]) + [machine_state["hinge_angle"]] +\
					  list(machine_state["lid_pos"]) + list(machine_state["lid_size"]) +\
		              robot_state_flat + list(goal_sample.goal)
		skill_state = np.array(skill_state)
		return skill_state, prep_info

	@staticmethod
	def _open_lid_reward_fn(*args, state, goal_sample):
		machine_state = state[args[0]]
		grip_to_handle = machine_state["grip_to_lid"]
		hinge_angle = machine_state["hinge_angle"]
		grasp_handle = machine_state["grasped"]

		goal = float(goal_sample.goal)
		joint_diff = abs(goal - hinge_angle)

		r_reach = (1 - np.tanh(10.0 * np.linalg.norm(grip_to_handle))) * 0.25
		r_grasp = grasp_handle * 0.05 + r_reach
		r_open = (1 - np.tanh(5.0 * joint_diff)) * 0.65 + r_grasp

		r_fin = 0.
		if ServeCoffeeEnv._open_lid_check_success(*args, state=state, goal_sample=goal_sample):
			r_fin = 1.

		return max(r_reach, r_grasp, r_open, r_fin)

	@staticmethod
	def _open_lid_get_achieved_goal(*args, state):
		machine_state = state[args[0]]
		hinge_angle = machine_state["hinge_angle"]
		return np.array([hinge_angle])

	@staticmethod
	def _open_lid_check_success(*args, state, goal_sample):
		achieved_goal = ServeCoffeeEnv._open_lid_get_achieved_goal(*args, state=state)
		desired_goal = goal_sample.goal
		machine_state = state[args[0]]
		grasp_handle = machine_state["grasped"]
		return np.allclose(achieved_goal, desired_goal, atol=10./180.*np.pi) and not grasp_handle

	@staticmethod
	def _close_lid_sampler(*args, state, rng):
		machine_state = state[args[0]]

		lid_pos = machine_state["lid_pos"]
		eef_yaw = 0
		# todo calc rotation

		wp_ee_pos = lid_pos + np.array([0, 0, 0.04])
		eef_quat = state[robot]["eef_quat"]
		grip_qpos = state[robot]["gripper_qpos"]
		grip_qpos = -1

		tar_hinge_angle = 0.
		goal = np.array([tar_hinge_angle])

		return SampElem(wp_eef_pos=wp_ee_pos, delta_yaw=eef_yaw,
		                grip_qpos=grip_qpos, goal=goal)

	@staticmethod
	def _close_lid_get_state(*args, state, goal_sample):

		prep_info = dict()
		prep_info["wp_eef_pos"] = goal_sample.wp_eef_pos
		prep_info["delta_yaw"] = goal_sample.delta_yaw
		prep_info["grip_qpos"] = goal_sample.grip_qpos
		prep_info["eef_pos"] = state[robot]["eef_pos"]
		prep_info["eef_quat"] = state[robot]["eef_quat"]

		machine_state = state[args[0]]
		robot_state_flat = []
		for k, v in state[robot].items():
			robot_state_flat.extend(list(v))

		skill_state = list(machine_state["quat"]) + [machine_state["hinge_angle"]] + \
		              list(machine_state["lid_pos"]) + list(machine_state["lid_size"]) + \
		              robot_state_flat + list(goal_sample.goal)
		skill_state = np.array(skill_state)
		return skill_state, prep_info

	@staticmethod
	def _close_lid_reward_fn(*args, state, goal_sample):
		machine_state = state[args[0]]
		grip_to_handle = machine_state["grip_to_lid"]
		hinge_angle = machine_state["hinge_angle"]
		grasp_handle = machine_state["grasped"]

		goal = float(goal_sample.goal)
		joint_diff = abs(goal - hinge_angle)

		r_reach = (1 - np.tanh(10.0 * np.linalg.norm(grip_to_handle))) * 0.25
		r_grasp = grasp_handle * 0.05 + r_reach
		r_open = (1 - np.tanh(5.0 * joint_diff)) * 0.65 + r_grasp

		r_fin = 0.
		if ServeCoffeeEnv._close_lid_check_success(*args, state=state, goal_sample=goal_sample):
			r_fin = 1.

		return max(r_reach, r_grasp, r_open, r_fin)

	@staticmethod
	def _close_lid_get_achieved_goal(*args, state):
		machine_state = state[args[0]]
		hinge_angle = machine_state["hinge_angle"]
		return np.array([hinge_angle])

	@staticmethod
	def _close_lid_check_success(*args, state, goal_sample):
		achieved_goal = ServeCoffeeEnv._close_lid_get_achieved_goal(*args, state=state)
		desired_goal = goal_sample.goal
		machine_state = state[args[0]]
		grasp_handle = machine_state["grasped"]
		return np.allclose(achieved_goal, desired_goal, atol=10./180.*np.pi) and not grasp_handle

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

		pod_name = self.entity2sensor_name[self.pod_entity]
		pod_state = OrderedDict(quat=obs[f"{pod_name}_quat"],
		                        tip=obs[f"{pod_name}_tip"],
		                        grasped=obs[f"{pod_name}_grasped"],
		                        size=obs[f"{pod_name}_size"],
		                        grip_dist=obs[f"{pod_name}_grip_dist"],
		                        top_site=obs[f"{pod_name}_top_site"]
		                        )
		full_state[self.pod_entity] = pod_state

		cabinet_name = self.entity2sensor_name[self.cabinet_entity]
		cabinet_state = OrderedDict(quat=obs[f"{cabinet_name}_quat"],
		                            tip=obs[f"{cabinet_name}_tip"],
		                            place=obs[f"{cabinet_name}_place"],
		                            joint_qpos=obs[f"{cabinet_name}_joint_qpos"],
		                            grasped=obs[f"{cabinet_name}_grasped"],
		                            grip_to_handle=obs[f"{cabinet_name}_grip_to_handle"],
		                            grip_to_place=obs[f"{cabinet_name}_grip_to_place"]
		                            )
		full_state[self.cabinet_entity] = cabinet_state

		machine_name = self.entity2sensor_name[self.machine_entity]
		machine_state = OrderedDict(quat=obs[f"{machine_name}_quat"],
		                            holder_pos=obs[f"{machine_name}_holder_pos"],
		                            holder_size=obs[f"{machine_name}_holder_size"],
		                            lid_pos=obs[f"{machine_name}_lid_pos"],
		                            lid_size=obs[f"{machine_name}_lid_size"],
		                            hinge_angle=obs[f"{machine_name}_hinge_angle"],
		                            grasped=obs[f"{machine_name}_grasped"],
		                            grip_to_lid=obs[f"{machine_name}_grip_to_lid"]
		                            )
		full_state[self.machine_entity] = machine_state

		self.latest_state = full_state.copy()
		return full_state

	def get_operators(self):
		return {self.PickFromOp.name: self.PickFromOp,
		        self.InsertOp.name: self.InsertOp,
		        self.OpenCabinetOp.name: self.OpenCabinetOp,
		        self.CloseCabinetOp.name: self.CloseCabinetOp,
		        self.OpenLidOp.name: self.OpenLidOp,
		        self.CloseLidOp.name: self.CloseLidOp}

	def get_state_predicates(self):
		return [self.IsCabinet, self.IsPod, self.IsMachine, self.HandEmpty,
		        self.Holding, self.IsCabinetOpen, self.IsCabinetClose,
		        self.IsLidOpen, self.IsLidClose, self.In]

	def get_goal_descriptions(self):
		return [LiteralConjunction([self.In(self.pod_entity, self.machine_entity),
		                            self.IsCabinetClose(self.cabinet_entity),
		                            self.IsLidClose(self.machine_entity)]),]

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
		super(ServeCoffeeBase, self).reset()
		for _ in range(20):
			self.step(np.zeros(5, ), is_delta=True)


