from collections import namedtuple

DataElem = namedtuple("DataElem", ["op_name", "skill_name", "sim_state",
                                   "params", "goal_sample",])

TrainPlanRes = namedtuple("TrainPlanRes", ["success", "data", "skeleton", "info"])

ExeRes = namedtuple("ExeRes", ["success", "rewards", "ending_state", "goal_sample", "progress"])

SampElem = namedtuple("SampElem", ["goal", "wp_eef_pos", "grip_qpos", "delta_yaw"])