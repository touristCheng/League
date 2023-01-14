from collections import OrderedDict
import numpy as np

from robosuite.utils.transform_utils import convert_quat
from robosuite.utils.mjcf_utils import CustomMaterial
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite_task_zoo.models.peg_in_hole import BlockArena, PegObject
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.placement_samplers import UniformRandomSampler, SequentialCompositeSampler
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.buffers import DeltaBuffer, RingBuffer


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

class PegInHoleBase(SingleArmEnv):
    """
    This class corresponds to the stacking task for a single robot arm.

    Args:
        robots (str or list of str): Specification for specific robot arm(s) to be instantiated within this env
            (e.g: "Sawyer" would generate one arm; ["Panda", "Panda", "Sawyer"] would generate three robot arms)
            Note: Must be a single single-arm robot!

        env_configuration (str): Specifies how to position the robots within the environment (default is "default").
            For most single arm environments, this argument has no impact on the robot setup.

        controller_configs (str or list of dict): If set, contains relevant controller parameters for creating a
            custom controller. Else, uses the default controller for this specific task. Should either be single
            dict if same controller is to be used for all robots or else it should be a list of the same length as
            "robots" param

        gripper_types (str or list of str): type of gripper, used to instantiate
            gripper models from gripper factory. Default is "default", which is the default grippers(s) associated
            with the robot(s) the 'robots' specification. None removes the gripper, and any other (valid) model
            overrides the default gripper. Should either be single str if same gripper type is to be used for all
            robots or else it should be a list of the same length as "robots" param

        initialization_noise (dict or list of dict): Dict containing the initialization noise parameters.
            The expected keys and corresponding value types are specified below:

            :`'magnitude'`: The scale factor of uni-variate random noise applied to each of a robot's given initial
                joint positions. Setting this value to `None` or 0.0 results in no noise being applied.
                If "gaussian" type of noise is applied then this magnitude scales the standard deviation applied,
                If "uniform" type of noise is applied then this magnitude sets the bounds of the sampling range
            :`'type'`: Type of noise to apply. Can either specify "gaussian" or "uniform"

            Should either be single dict if same noise value is to be used for all robots or else it should be a
            list of the same length as "robots" param

            :Note: Specifying "default" will automatically use the default noise settings.
                Specifying None will automatically create the required dict with "magnitude" set to 0.0.

        table_full_size (3-tuple): x, y, and z dimensions of the table.

        table_friction (3-tuple): the three mujoco friction parameters for
            the table.

        use_camera_obs (bool): if True, every observation includes rendered image(s)

        use_object_obs (bool): if True, include object (cube) information in
            the observation.

        reward_scale (None or float): Scales the normalized reward function by the amount specified.
            If None, environment reward remains unnormalized

        reward_shaping (bool): if True, use dense rewards.

        placement_initializer (ObjectPositionSampler): if provided, will
            be used to place objects on every reset, else a UniformRandomSampler
            is used by default.

        has_renderer (bool): If true, render the simulation state in
            a viewer instead of headless mode.

        has_offscreen_renderer (bool): True if using off-screen rendering

        render_camera (str): Name of camera to render if `has_renderer` is True. Setting this value to 'None'
            will result in the default angle being applied, which is useful as it can be dragged / panned by
            the user using the mouse

        render_collision_mesh (bool): True if rendering collision meshes in camera. False otherwise.

        render_visual_mesh (bool): True if rendering visual meshes in camera. False otherwise.

        render_gpu_device_id (int): corresponds to the GPU device id to use for offscreen rendering.
            Defaults to -1, in which case the device will be inferred from environment variables
            (GPUS or CUDA_VISIBLE_DEVICES).

        control_freq (float): how many control signals to receive in every second. This sets the amount of
            simulation time that passes between every action input.

        horizon (int): Every episode lasts for exactly @horizon timesteps.

        ignore_done (bool): True if never terminating the environment (ignore @horizon).

        hard_reset (bool): If True, re-loads model, sim, and render object upon a reset call, else,
            only calls sim.reset and resets all robosuite-internal variables

        camera_names (str or list of str): name of camera to be rendered. Should either be single str if
            same name is to be used for all cameras' rendering or else it should be a list of cameras to render.

            :Note: At least one camera must be specified if @use_camera_obs is True.

            :Note: To render all robots' cameras of a certain type (e.g.: "robotview" or "eye_in_hand"), use the
                convention "all-{name}" (e.g.: "all-robotview") to automatically render all camera images from each
                robot's camera list).

        camera_heights (int or list of int): height of camera frame. Should either be single int if
            same height is to be used for all cameras' frames or else it should be a list of the same length as
            "camera names" param.

        camera_widths (int or list of int): width of camera frame. Should either be single int if
            same width is to be used for all cameras' frames or else it should be a list of the same length as
            "camera names" param.

        camera_depths (bool or list of bool): True if rendering RGB-D, and RGB otherwise. Should either be single
            bool if same depth setting is to be used for all cameras or else it should be a list of the same length as
            "camera names" param.

    Raises:
        AssertionError: [Invalid number of robots specified]
    """

    def __init__(
        self,
        robots,
        env_configuration="default",
        controller_configs=None,
        gripper_types="default",
        initialization_noise="default",
        table_full_size=(0.8, 0.8, 0.05),
        table_friction=(1., 5e-3, 1e-4),
        table_offset=(0, 0, 0.8),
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
        task_config=None,
    ):
        # settings for table top
        self.table_full_size = table_full_size
        self.table_friction = table_friction
        self.table_offset = np.array(table_offset)

        # reward configuration
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping

        # whether to use ground-truth object states
        self.use_object_obs = use_object_obs

        # object placement initializer
        self.placement_initializer = placement_initializer

        # Get config
        self.task_config = DEFAULT_PEG_IN_HOLE_CONFIG.copy()
        if task_config is not None:
            self.task_config.update(task_config)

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

    def _load_model(self):
        """
        Loads an xml model, puts it in self.model
        """
        super()._load_model()

        # Adjust base pose accordingly
        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)

        # load model for table top workspace
        mujoco_arena = BlockArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )

        # Arena always gets set to zero origin
        mujoco_arena.set_origin([0, 0, 0])

        self.peg = PegObject(name='peg', xml_file="peg.xml")
        self.peg2 = PegObject(name="peg2", xml_file="peg2.xml")

        objs = [self.peg, self.peg2]
        rot_deg = 10./180.*np.pi
        rotation = [-rot_deg, rot_deg]
        self.placement_initializer = SequentialCompositeSampler(name="ObjectSampler")
        for obj, y_range in zip(objs, ([0.33, 0.33], [0.05, 0.05])):

            self.placement_initializer.append_sampler(
                sampler=UniformRandomSampler(
                    name=f"{obj.name}Sampler",
                    mujoco_objects=obj,
                    x_range=[0.08, 0.08],
                    y_range=y_range,
                    rotation=rotation,
                    ensure_object_boundary_in_range=False,
                    ensure_valid_placement=True,
                    reference_pos=self.table_offset,
                    z_offset=0.01,
                )
            )

        # task includes arena, robot, and objects of interest
        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=objs,
        )

    def _setup_references(self):
        super()._setup_references()
        self.block_body_id = self.sim.model.body_name2id("block")
        self.block2_body_id = self.sim.model.body_name2id("block2")
        self.peg_body_id = self.sim.model.body_name2id(self.peg.root_body)
        self.peg2_body_id = self.sim.model.body_name2id(self.peg2.root_body)

        self.hole_id2sensor_name = OrderedDict()
        self.hole_id2sensor_name[self.block_body_id] = f"hole{self.block_body_id}"
        self.hole_id2sensor_name[self.block2_body_id] = f"hole{self.block2_body_id}"

        self.peg_id2sensor_name = OrderedDict()
        self.peg_id2sensor_name[self.peg_body_id] = f"peg{self.peg_body_id}"
        self.peg_id2sensor_name[self.peg2_body_id] = f"peg{self.peg2_body_id}"

        self.peg_id2obj = {self.peg_body_id: self.peg,
                           self.peg2_body_id: self.peg2}

    def _reset_internal(self):
        """
        Resets simulation internal configurations.
        """
        self.deterministic_reset = True
        super()._reset_internal()
        self.deterministic_reset = False

        # Reset all object positions using initializer sampler if we're not directly loading from an xml
        if not self.deterministic_reset:

            # Sample from the placement initializer for all objects
            object_placements = self.placement_initializer.sample()

            # Loop through all objects and reset their positions
            for obj_pos, obj_quat, obj in object_placements.values():
                self.sim.data.set_joint_qpos(obj.joints[0], np.concatenate([np.array(obj_pos), np.array(obj_quat)]))

        self.ee_force_bias = np.zeros(3)
        self.ee_torque_bias = np.zeros(3)
        self._history_force_torque = RingBuffer(dim=6, length=16)
        self._recent_force_torque = []


    def _create_hole_sensors(self, hole_id):
        modality = "object"

        @sensor(modality=modality)
        def hole_pos(obs_cache):
            return np.array(self.sim.data.body_xpos[hole_id])

        @sensor(modality=modality)
        def hole_mat(obs_cache):
            return self.sim.data.body_xmat[hole_id]

        sensors = [hole_pos, hole_mat]
        sensor_name = self.hole_id2sensor_name[hole_id]
        names = [f"{sensor_name}_pos", f"{sensor_name}_mat"]
        return sensors, names

    def _create_peg_sensors(self, peg_id):
        modality = "object"

        @sensor(modality=modality)
        def peg_pos(obs_cache):
            return np.array(self.sim.data.body_xpos[peg_id])

        @sensor(modality=modality)
        def peg_mat(obs_cache):
            return self.sim.data.body_xmat[peg_id]

        @sensor(modality=modality)
        def peg_quat(obs_cache):
            return convert_quat(
                np.array(self.sim.data.body_xquat[peg_id]), to="xyzw"
            )

        @sensor(modality=modality)
        def peg_grasped(obs_cache):
            tip_geom = self.peg_id2obj[peg_id].important_geoms["tip"]
            return self._check_grasp(gripper=self.robots[0].gripper, object_geoms=tip_geom)

        @sensor(modality=modality)
        def grip_to_peg(obs_cache):
            peg = self.peg_id2obj[peg_id]
            dist = self._gripper_to_target(
                gripper=self.robots[0].gripper,
                target=peg.important_sites["tip"],
                target_type="site",
                return_distance=False,
            )
            return dist

        @sensor(modality=modality)
        def peg_tip(obs_cache):
            _peg_tip = self.peg_id2obj[peg_id].important_sites["tip"]
            tip_pos = np.array(self.sim.data.get_site_xpos(_peg_tip))
            return tip_pos

        sensors = [peg_pos, peg_mat, peg_quat,
                   peg_tip, peg_grasped, grip_to_peg]
        sensor_name = self.peg_id2sensor_name[peg_id]
        names = [f"{sensor_name}_pos", f"{sensor_name}_mat",
                 f"{sensor_name}_quat", f"{sensor_name}_tip",
                 f"{sensor_name}_grasped", f"{sensor_name}_grip_dist"]
        return sensors, names

    def _setup_observables(self):
        """
        Sets up observables to be used for this environment. Creates object-based observables if enabled

        Returns:
            OrderedDict: Dictionary mapping observable names to its corresponding Observable object
        """
        observables = super()._setup_observables()
        observables["robot0_joint_pos"]._active = True
        assert self.use_object_obs
        if self.use_object_obs:
            sensors = []
            names = []
            # Also append handle qpos if we're using a locked drawer version with rotatable handle
            for peg_id in self.peg_id2sensor_name.keys():
                _sensors, _names = self._create_peg_sensors(peg_id)
                sensors += _sensors
                names += _names
            for hole_id in self.hole_id2sensor_name.keys():
                _sensors, _names = self._create_hole_sensors(hole_id)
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

    def visualize(self, vis_settings):
        """
        In addition to super call, visualize gripper site proportional to the distance to the cube.

        Args:
            vis_settings (dict): Visualization keywords mapped to T/F, determining whether that specific
                component should be visualized. Should have "grippers" keyword as well as any other relevant
                options specified.
        """
        # Run superclass method first
        super().visualize(vis_settings=vis_settings)

        # Color the gripper visualization site according to its distance to the cube
        if vis_settings["grippers"]:
            self._visualize_gripper_to_target(gripper=self.robots[0].gripper, target=self.peg)





