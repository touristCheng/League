from collections import OrderedDict
import numpy as np
from copy import deepcopy
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv

# from robosuite.models.arenas import TableArena
from robosuite_task_zoo.models.serve_coffee.models.arenas import TableArena
from robosuite.utils.transform_utils import convert_quat

# from robosuite.models.tasks import ManipulationTask
from robosuite_task_zoo.models.serve_coffee.models.tasks import ManipulationTask
from robosuite.utils.placement_samplers import UniformRandomSampler, SequentialCompositeSampler
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.mjcf_utils import CustomMaterial, array_to_string, find_elements, add_material
from robosuite.utils.buffers import RingBuffer

from robosuite_task_zoo.models.serve_coffee import CoffeeMachineObject, CoffeeMachinePodObject
from robosuite_task_zoo.models.serve_coffee import BottleObject, CabinetObject
from robosuite.utils.mjcf_utils import get_ids

import robosuite.utils.transform_utils as T
import time


class ServeCoffeeBase(SingleArmEnv):
    def __init__(
        self,
        robots,
        env_configuration="default",
        controller_configs=None,
        gripper_types="default",
        initialization_noise="default",
        use_latch=False,
        use_camera_obs=True,
        use_object_obs=True,
        reward_scale=1.0,
        reward_shaping=False,
        placement_initializer=None,
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="frontview",
        render_collision_mesh=False,
        render_visual_mesh=True,
        render_gpu_device_id=-1,
        control_freq=20,
        horizon=1000,
        ignore_done=False,
        hard_reset=True,
        camera_names="agentview",
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
        contact_threshold=2.0
    ):
        # settings for table top (hardcoded since it's not an essential part of the environment)
        self.table_full_size = (0.8, 0.8, 0.05)
        self.table_offset = (-0., 0, 0.8)

        # reward configuration
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping

        # whether to use ground-truth object states
        self.use_object_obs = use_object_obs

        # object placement initializer
        self.placement_initializer = placement_initializer

        # ee resets
        self.ee_force_bias = np.zeros(3)
        self.ee_torque_bias = np.zeros(3)

        # Thresholds
        self.contact_threshold = contact_threshold

        # History observations
        self._history_force_torque = None
        self._recent_force_torque = None
        
        self.objects = []

        super().__init__(
            robots=robots,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            mount_types="default",
            gripper_types=gripper_types,
            initialization_noise=initialization_noise,
            use_camera_obs=use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            render_camera=render_camera,
            render_collision_mesh=render_collision_mesh,
            render_visual_mesh=render_visual_mesh,
            render_gpu_device_id=render_gpu_device_id,
            control_freq=control_freq,
            horizon=horizon,
            ignore_done=ignore_done,
            hard_reset=hard_reset,
            camera_names=camera_names,
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            camera_depths=camera_depths,
        )

        # names = self.cabinet_object.bodies
        # print(names)
        # ids = [self.sim.model.body_name2id(x) for x in names]
        # print(ids)
        # pos1 = self.sim.data.body_xpos[ids[0]]
        # pos2 = self.sim.data.body_xpos[ids[1]]
        # pos3 = self.sim.data.body_xpos[ids[2]]
        # print(pos1, pos2, pos3)

        # name = self.sorting_object.important_geoms["handle"]
        # ind = self.sim.model.body_name2id(name)
        # pos = self.sim.data.body_xpos[ind]
        # print(pos)
        # assert 0
        # site = self.sorting_object.important_sites["handle"]
        # print(site)
        # site_pos = np.array(self.sim.data.get_site_xpos(site))
        # print(site_pos)

    def _load_model(self):
        """
        Loads an xml model, puts it in self.model
        """
        super()._load_model()

        # Adjust base pose accordingly
        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)

        # load model for table top workspace
        mujoco_arena = TableArena(
            table_full_size=self.table_full_size,
            table_offset=self.table_offset,
            table_friction=(0.6, 0.005, 0.0001)
        )

        # Arena always gets set to zero origin
        mujoco_arena.set_origin([0, 0, 0])

        # Modify default agentview camera
        mujoco_arena.set_camera(
            camera_name="agentview",
            pos=[0.5386131746834771, -4.392035683362857e-09, 1.4903500240372423],
            quat=[0.6380177736282349, 0.3048497438430786, 0.30484986305236816, 0.6380177736282349]
        )

        mujoco_arena.set_camera(
            camera_name="sideview",
            pos=[0.5586131746834771, 0.3, 1.2903500240372423],
            quat=[0.4144233167171478, 0.3100920617580414, 0.49641484022140503, 0.6968992352485657]
        )
        
        bread = CustomMaterial(
            texture="Bread",
            tex_name="bread",
            mat_name="MatBread",
            tex_attrib={"type": "cube"},
            mat_attrib={"texrepeat": "3 3", "specular": "0.4","shininess": "0.1"}
        )

        darkwood = CustomMaterial(
            texture="WoodDark",
            tex_name="darkwood",
            mat_name="MatDarkWood",
            tex_attrib={"type": "cube"},
            mat_attrib={"texrepeat": "3 3", "specular": "0.4","shininess": "0.1"}
        )

        lightwood = CustomMaterial(
            texture="WoodLight",
            tex_name="lightwood",
            mat_name="MatLightWood",
            tex_attrib={"type": "cube"},
            mat_attrib={"texrepeat": "3 3", "specular": "0.4","shininess": "0.1"}
        )

        metal = CustomMaterial(
            texture="Metal",
            tex_name="metal",
            mat_name="MatMetal",
            tex_attrib={"type": "cube"},
            mat_attrib={"specular": "1", "shininess": "0.3", "rgba": "0.9 0.9 0.9 1"}
        )

        tex_attrib = {
            "type": "cube"
        }

        mat_attrib = {
            "texrepeat": "1 1",
            "specular": "0.4",
            "shininess": "0.1"
        }
        
        greenwood = CustomMaterial(
            texture="WoodGreen",
            tex_name="greenwood",
            mat_name="greenwood_mat",
            tex_attrib=tex_attrib,
            mat_attrib=mat_attrib,
        )
        redwood = CustomMaterial(
            texture="WoodRed",
            tex_name="redwood",
            mat_name="MatRedWood",
            tex_attrib=tex_attrib,
            mat_attrib=mat_attrib,
        )
        
        bluewood = CustomMaterial(
            texture="WoodBlue",
            tex_name="bluewood",
            mat_name="handle1_mat",
            tex_attrib={"type": "cube"},
            mat_attrib={"texrepeat": "1 1", "specular": "0.4", "shininess": "0.1"},
        )

        ceramic = CustomMaterial(
            texture="Ceramic",
            tex_name="ceramic",
            mat_name="MatCeramic",
            tex_attrib=tex_attrib,
            mat_attrib=mat_attrib,
        )

        ingredient_size = [0.03, 0.018, 0.025]

        self.coffee_pod = CoffeeMachinePodObject(name="coffee_pod")
        self.coffee_machine = CoffeeMachineObject(name="coffee_machine")

        self.cabinet_object = CabinetObject(
            xml_file="cabinet3.xml",
            name="CabinetObject")

        z_base = 0.1
        y_base = 0.32
        x_base = 0.1

        cabinet_object = self.cabinet_object.get_obj()
        cabinet_object.set("pos", array_to_string((x_base, y_base, z_base)))
        mujoco_arena.table_body.append(cabinet_object)

        for obj_body in [
            self.cabinet_object,
        ]:
            for material in [lightwood, darkwood, metal, redwood, bluewood, ceramic, ]:
                tex_element, mat_element, _, used = add_material(root=obj_body.worldbody,
                                                                 naming_prefix=obj_body.naming_prefix,
                                                                 custom_material=deepcopy(material))
                obj_body.asset.append(tex_element)
                obj_body.asset.append(mat_element)

        self.placement_initializer = SequentialCompositeSampler(name="ObjectSampler")

        self.placement_initializer.append_sampler(
            sampler=UniformRandomSampler(
                name="ObjectSampler-coffee_machine",
                mujoco_objects=self.coffee_machine,
                x_range=[0.05,  0.05],
                y_range=[-0.25, -0.25],
                rotation=(np.pi/2, np.pi/2),
                rotation_axis='z',
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=self.table_offset,
                z_offset=0.02,
            ),
        )

        self.placement_initializer.append_sampler(
            sampler=UniformRandomSampler(
                name="ObjectSampler-pod",
                mujoco_objects=self.coffee_pod,
                x_range=[x_base, x_base],
                y_range=[y_base-0.055, y_base-0.055],
                rotation=(-0., 0.),
                rotation_axis='z',
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=self.table_offset,
                z_offset=z_base + 0.02,
            ),
        )
        #

        mujoco_objects = [
            self.coffee_machine,
            self.coffee_pod
        ]

        # task includes arena, robot, and objects of interest
        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots], 
            mujoco_objects=mujoco_objects,
        )
        self.objects = [
            self.coffee_machine,
            self.coffee_pod,
            self.cabinet_object,
        ]
        self.model.merge_assets(self.cabinet_object)

    def _setup_references(self):
        """
        Sets up references to important components. A reference is typically an
        index or a list of indices that point to the corresponding elements
        in a flatten array, which is how MuJoCo stores physical simulation data.
        """
        super()._setup_references()

        self.cabinet_qpos_addrs = self.sim.model.get_joint_qpos_addr(self.cabinet_object.joints[0])
        #
        self.cabinet_object_id = self.sim.model.body_name2id(self.cabinet_object.root_body)
        self.cabinet_id2sensor_name = OrderedDict()
        self.cabinet_id2sensor_name[self.cabinet_object_id] = f"cabinet{self.cabinet_object_id}"
        #

        self.coffee_machine_id = self.sim.model.body_name2id(self.coffee_machine.root_body)
        self.holder_id = self.sim.model.body_name2id("coffee_machine_pod_holder_root")
        self.lid_id = self.sim.model.body_name2id("coffee_machine_lid_main")

        self.lid_geom_name = "coffee_machine_lid_g0"
        self.hinge_qpos_addr = self.sim.model.get_joint_qpos_addr("coffee_machine_lid_main_joint0")

        # size of bounding box for pod holder
        self.holder_size = self.coffee_machine.pod_holder_size
        self.lid_size = self.coffee_machine.lid_size
        self.pod_size = self.coffee_pod.get_bounding_box_size()

        self.coffee_machine_id2sensor_name = OrderedDict()
        self.coffee_machine_id2sensor_name[self.coffee_machine_id] = f"machine{self.coffee_machine_id}"

        self.pod_id = self.sim.model.body_name2id(self.coffee_pod.root_body)
        self.pod_id2sensor_name = OrderedDict()
        self.pod_id2sensor_name[self.pod_id] = f"pod{self.pod_id}"

    def _create_coffee_machine_sensors(self,):
        modality = "object"
        machine_obj = self.coffee_machine

        @sensor(modality=modality)
        def machine_quat(obs_cache):
            return convert_quat(
                np.array(self.sim.data.body_xquat[self.coffee_machine_id]), to="xyzw"
            )

        @sensor(modality=modality)
        def holder_pos(obs_cache):
            holder_pos = np.array(self.sim.data.body_xpos[self.holder_id])
            return holder_pos

        @sensor(modality=modality)
        def holder_size(obs_cache):
            return self.holder_size

        @sensor(modality=modality)
        def lid_pos(obs_cache):
            lid_pos = np.array(self.sim.data.body_xpos[self.lid_id])
            return lid_pos

        @sensor(modality=modality)
        def lid_size(obs_cache):
            return self.lid_size

        @sensor(modality=modality)
        def hinge_angle(obs_cache):
            hinge_angle = self.sim.data.qpos[self.hinge_qpos_addr]
            return hinge_angle

        @sensor(modality=modality)
        def lid_grasped(obs_cache):
            return self._check_grasp(
                gripper=self.robots[0].gripper,
                object_geoms=self.lid_geom_name
            )

        @sensor(modality=modality)
        def grip_to_lid(obs_cache):
            lid_pos = np.array(self.sim.data.body_xpos[self.lid_id])
            gripper_pos = self.sim.data.get_site_xpos(self.robots[0].gripper.important_sites["grip_site"])
            dist = np.linalg.norm(lid_pos - gripper_pos)
            return dist

        sensors = [machine_quat, holder_pos, holder_size, lid_pos,
                   lid_size, hinge_angle, lid_grasped, grip_to_lid]
        sensor_name = self.coffee_machine_id2sensor_name[self.coffee_machine_id]
        names = [f"{sensor_name}_quat", f"{sensor_name}_holder_pos", f"{sensor_name}_holder_size",
                 f"{sensor_name}_lid_pos", f"{sensor_name}_lid_size", f"{sensor_name}_hinge_angle",
                 f"{sensor_name}_grasped", f"{sensor_name}_grip_to_lid"]
        return sensors, names

    def _create_cabinet_sensors(self, cabinet_id):
        modality = "object"
        cabinet_obj = self.cabinet_object

        @sensor(modality=modality)
        def cabinet_quat(obs_cache):
            return convert_quat(
                np.array(self.sim.data.body_xquat[cabinet_id]), to="xyzw"
            )

        @sensor(modality=modality)
        def cabinet_tip(obs_cache):
            _cab_tip = cabinet_obj.important_sites["tip"]
            tip_pos = np.array(self.sim.data.get_site_xpos(_cab_tip))
            return tip_pos

        @sensor(modality=modality)
        def cabinet_place(obs_cache):
            _cab_place = cabinet_obj.important_sites["place"]
            place_pos = np.array(self.sim.data.get_site_xpos(_cab_place))
            return place_pos

        @sensor(modality=modality)
        def handle_grasped(obs_cache):
            cabinet_handle = cabinet_obj.important_geoms["handle"]
            return self._check_grasp(gripper=self.robots[0].gripper, object_geoms=cabinet_handle)

        @sensor(modality=modality)
        def grip_to_handle(obs_cache):
            cabinet_tip = cabinet_obj.important_sites["tip"]
            dist = self._gripper_to_target(
                gripper=self.robots[0].gripper,
                target=cabinet_tip,
                target_type="site",
                return_distance=False,
            )
            return dist

        @sensor(modality=modality)
        def grip_to_place(obs_cache):
            cabinet_place = cabinet_obj.important_sites["place"]
            dist = self._gripper_to_target(
                gripper=self.robots[0].gripper,
                target=cabinet_place,
                target_type="site",
                return_distance=False,
            )
            return dist

        @sensor(modality=modality)
        def joint_qpos(obs_cache):
            qpos_addr = self.sim.model.get_joint_qpos_addr(cabinet_obj.joints[0])
            qpos = np.array([self.sim.data.qpos[qpos_addr]])
            return qpos

        sensors = [cabinet_quat, cabinet_tip, cabinet_place, joint_qpos,
                   handle_grasped, grip_to_handle, grip_to_place]
        sensor_name = self.cabinet_id2sensor_name[cabinet_id]
        names = [f"{sensor_name}_quat", f"{sensor_name}_tip", f"{sensor_name}_place", f"{sensor_name}_joint_qpos",
                 f"{sensor_name}_grasped", f"{sensor_name}_grip_to_handle", f"{sensor_name}_grip_to_place"]
        return sensors, names

    def _create_pod_sensors(self, pod_id):
        modality = "object"
        pod_obj = self.coffee_pod

        @sensor(modality=modality)
        def object_quat(obs_cache):
            return convert_quat(
                np.array(self.sim.data.body_xquat[pod_id]), to="xyzw"
            )

        @sensor(modality=modality)
        def object_pos(obs_cache):
            return np.array(self.sim.data.body_xpos[pod_id])

        @sensor(modality=modality)
        def object_tip(obs_cache):
            return np.array(self.sim.data.body_xpos[pod_id])

        @sensor(modality=modality)
        def object_grasped(obs_cache):
            return self._check_grasp(
                gripper=self.robots[0].gripper,
                object_geoms=[g for g in pod_obj.contact_geoms]
            )

        @sensor(modality=modality)
        def object_size(obs_cache):
            return self.pod_size

        @sensor(modality=modality)
        def object_top_site(obs_cache):
            return pod_obj.top_offset

        @sensor(modality=modality)
        def grip_to_handle(obs_cache):
            obj_pos = np.array(self.sim.data.body_xpos[pod_id])
            grip_pos = self.sim.data.get_site_xpos(self.robots[0].gripper.important_sites["grip_site"])
            return obj_pos - grip_pos

        sensors = [object_quat, object_tip, object_grasped, object_size,
                   grip_to_handle, object_top_site]
        sensor_name = self.pod_id2sensor_name[pod_id]
        names = [f"{sensor_name}_quat", f"{sensor_name}_tip",
                 f"{sensor_name}_grasped", f"{sensor_name}_size",
                 f"{sensor_name}_grip_dist", f"{sensor_name}_top_site"]

        return sensors, names

    def _setup_observables(self):
        """
        Sets up observables to be used for this environment. Creates object-based observables if enabled

        Returns:
            OrderedDict: Dictionary mapping observable names to its corresponding Observable object
        """
        observables = super()._setup_observables()

        observables["robot0_joint_pos"]._active = True
        
        # low-level object information
        if self.use_object_obs:
            sensors = []
            names = []

            for ind in self.cabinet_id2sensor_name.keys():
                _sensors, _names = self._create_cabinet_sensors(ind)
                sensors += _sensors
                names += _names

            for ind in self.pod_id2sensor_name.keys():
                _sensors, _names = self._create_pod_sensors(ind)
                sensors += _sensors
                names += _names

            _sensors, _names = self._create_coffee_machine_sensors()
            sensors += _sensors
            names += _names

            # Create observables
            for name, s in zip(names, sensors):
                observables[name] = Observable(
                    name=name,
                    sensor=s,
                    sampling_rate=self.control_freq,
                )

        return observables

    def _reset_internal(self):
        """
        Resets simulation internal configurations.
        """
        super()._reset_internal()

        # Reset all object positions using initializer sampler if we're not directly loading from an xml
        if not self.deterministic_reset:

            # Sample from the placement initializer for all objects
            object_placements = self.placement_initializer.sample()

            for obj_pos, obj_quat, obj in object_placements.values():
                self.sim.data.set_joint_qpos(obj.joints[0], np.concatenate([np.array(obj_pos), np.array(obj_quat)]))

        self.ee_force_bias = np.zeros(3)
        self.ee_torque_bias = np.zeros(3)
        self._history_force_torque = RingBuffer(dim=6, length=16)
        self._recent_force_torque = []

        self.sim.data.qpos[self.hinge_qpos_addr] = 2. * np.pi / 3.
        self.sim.forward()

    def step(self, action):
        if self.action_dim == 4:
            action = np.array(action)
            action = np.concatenate((action[:3], action[-1:]), axis=-1)
        
        self._recent_force_torque = []
        obs, reward, done, info = super().step(action)
        info["history_ft"] = np.clip(np.copy(self._history_force_torque.buf), a_min=None, a_max=2)
        info["recent_ft"] = np.array(self._recent_force_torque)
        done = self._check_success()

        # cabinet_obj = self.cabinet_id2obj[self.cabinet_object2_id]
        # qpos_addr = self.sim.model.get_joint_qpos_addr(cabinet_obj.joints[0])
        # qpos = self.sim.data.qpos[qpos_addr]
        # print(qpos)

        return obs, reward, done, info

    def reward(self, action=None):
        """
        Reward function for the task.

        Sparse un-normalized reward:

            - a discrete reward of 1.0 is provided if the drawer is opened

        Un-normalized summed components if using reward shaping:

            - Reaching: in [0, 0.25], proportional to the distance between drawer handle and robot arm
            - Rotating: in [0, 0.25], proportional to angle rotated by drawer handled
              - Note that this component is only relevant if the environment is using the locked drawer version

        Note that a successfully completed task (drawer opened) will return 1.0 irregardless of whether the environment
        is using sparse or shaped rewards

        Note that the final reward is normalized and scaled by reward_scale / 1.0 as
        well so that the max score is equal to reward_scale

        Args:
            action (np.array): [NOT USED]

        Returns:
            float: reward value
        """
        reward = 0.

        # sparse completion reward
        if self._check_success():
            reward = 1.0

        # Scale reward if requested
        if self.reward_scale is not None:
            reward *= self.reward_scale / 1.0

        return reward

    def _check_success(self):
        """
        Check if drawer has been opened.

        Returns:
            bool: True if drawer has been opened
        """
        return False


def make_env():
    import robosuite as suite
    options = {}
    options["robots"] = ["Panda"]

    controller_conf = suite.controllers.load_controller_config(default_controller="OSC_POSITION",)
    controller_conf["control_delta"] = True
    options["controller_configs"] = controller_conf
    options["env_name"] = "ServeCoffeeBase"

    view_name = "agentview"
    options["render_camera"] = view_name
    options["camera_names"] = view_name

    env = suite.make(**options,
                     has_renderer=True,
                     has_offscreen_renderer=False,
                     use_camera_obs=False,
                     ignore_done=True,
                     horizon=1e9,
                     control_freq=100,
                     use_object_obs=True,
                     )
    return env

if __name__ == '__main__':
    env = make_env()
    obs = env.reset()
    for i in range(10000000):
        action = np.zeros((4))
        action[-1] = 0
        next_o, r, done, env_info = env.step(action)
        env.render()
        print(next_o.keys())
        # print(next_o["machine26_hinge_angle"])
        print(next_o["machine26_holder_pos"])
        print(next_o["machine26_lid_pos"])
        # print(next_o["machine26_holder_size"])
        print(next_o["cabinet2_tip"])
        print(next_o["cabinet2_place"])
        print("pod: ", next_o["pod38_tip"])
        # assert 0
        # print(next_o.keys())
        # print(next_o["robot0_gripper_qpos"])
