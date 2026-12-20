# LEAGUE: Guided Skill Learning and Abstraction for Long-Horizon Manipulation

[Shuo Cheng](https://sites.google.com/view/shuocheng), [Danfei Xu](https://faculty.cc.gatech.edu/~danfei/)

Georgia Tech Robot Learning and Reasoning Lab

[**[Project Page]**](https://sites.google.com/view/guidedskill) &nbsp; [**[Paper]**](https://arxiv.org/abs/2210.12631) &nbsp; [**[Video]**](https://drive.google.com/file/d/1xG7cT_wlCAwvNzY8-_RTdDEcOKmpKmUR/view)

🏆 **IEEE Robotics and Automation Letters (RA-L), 2023: Best Paper Honorable Mention** (1 of 5 over 1200+ accepted papers)

🏆 **CoRL 2022 [Long Horizon Planning Workshop](https://gjstein.github.io/corl2022wkshp-long-horizon-planning/): Best Paper Finalist**

<p align="center">
  <a href="https://drive.google.com/file/d/1xG7cT_wlCAwvNzY8-_RTdDEcOKmpKmUR/view"><img src="demo/real_world.gif" width="720" alt="Real-world demo: StackAtTarget"></a>
  <br><em>Real-world demo (16× speed): stacking cubes, with environment perturbation.</em>
</p>

## Introduction

LEAGUE (**L**earning and **A**bstraction with **Gu**idanc**e**) is a framework that integrates task and motion planning (TAMP) with RL-based skill learning. It uses the symbolic interface of a task planner to guide RL-based skill learning, and builds abstract state spaces that let the learned skills be reused. LEAGUE outperforms baselines by large margins on challenging simulated long-horizon manipulation domains. The learned skills can be reused to solve new tasks in new domains, and they transfer to a physical robot.

## Demos

Click a GIF to watch the full video.

| PegInHole | StowHammer |
|:---:|:---:|
| [<img src="demo/peg_train.gif" width="400">](https://drive.google.com/file/d/1JGLFXv4n2CQY_xiShdKdwQOZ-d6YWV3C/view) | [<img src="demo/hammer_train.gif" width="400">](https://drive.google.com/file/d/1kiORwsBSiu5twcZHBRWnKAU_d7O7Kx9z/view) |

**Generalizing to new goals.** The same models are used without any updating.

| PegInHole: new goals | StowHammer: new goals |
|:---:|:---:|
| [<img src="demo/peg_new_goal.gif" width="400">](https://drive.google.com/file/d/16URl3DyNpx5hg7uK1sBsRr_sJ62kEitn/view) | [<img src="demo/hammer_new_goal.gif" width="400">](https://drive.google.com/file/d/1BtLJX2xc49DTr_-kw6AaHgdpsRZbTwvo/view) |

**Reusing skills in a new domain.**

| MakeCoffee |
|:---:|
| [<img src="demo/coffee_train.gif" width="400">](https://drive.google.com/file/d/1EKNnuuwgnk5ZXxblWGmpybjFlHgi50q2/view) |

## Installation

1. Create a Python 3.9 environment:
   ```bash
   conda create -n league python=3.9 && conda activate league
   ```
2. Install [MuJoCo 2.1](https://github.com/deepmind/mujoco/releases/tag/2.1.0) (extract it to `~/.mujoco/mujoco210`) and [mujoco-py](https://github.com/openai/mujoco-py).
3. Install [robosuite](https://robosuite.ai/docs/overview.html) **v1.3.1** and [RLkit](https://github.com/rail-berkeley/rlkit):
   ```bash
   pip install robosuite==1.3.1
   git clone https://github.com/rail-berkeley/rlkit.git && pip install --no-deps -e rlkit
   ```
4. Install the remaining dependencies:
   ```bash
   pip install -r requirements.txt
   ```

<details>
<summary><b>macOS (Apple Silicon)</b></summary>

`pip install robosuite==1.3.1` fails on arm64 because it pins `numba<=0.53.1`, which has no arm64 build. Install robosuite without its dependencies, and install a newer numba instead:

```bash
pip install --no-deps robosuite==1.3.1
pip install numba==0.56.4 numpy==1.22.4
```

Tested with mujoco-py 2.1.2.14, numba 0.56.4, numpy 1.22.4 and torch 1.13.1.
</details>

## Assets and Checkpoints

Download the [environment assets](https://drive.google.com/file/d/12tyOf1XwQci3XnEfqO2uczU47gjjea1R/view?usp=share_link) and the [pretrained checkpoints](https://drive.google.com/file/d/1Q21gPEdTNqmeNp0qynnb0xHBl38P0gQU/view?usp=sharing). You can also fetch them from the command line with [gdown](https://github.com/wkentaro/gdown):

```bash
pip install gdown
gdown 12tyOf1XwQci3XnEfqO2uczU47gjjea1R   # models.zip
gdown 1Q21gPEdTNqmeNp0qynnb0xHBl38P0gQU   # checkpoints.zip
unzip models.zip -d robosuite_task_zoo/   # -> robosuite_task_zoo/models/
unzip checkpoints.zip -d .                # -> checkpoints/
# the archive uses the old task names; rename to match the code
mv checkpoints/HammerPlace checkpoints/StowHammer
mv checkpoints/ServeCoffee checkpoints/MakeCoffee
```

## Usage

Run all commands from the repository root after setting up `PYTHONPATH`:

```bash
source source.rc
```

### Testing

Evaluate the pretrained skills with the task planner. `--render` opens the MuJoCo viewer; leave it out to run headless.

```bash
# PegInHole
python skill_learning/test_pddl_skills.py --task PegInHole  --ckpt_path ./checkpoints/PegInHole  --render
# StowHammer
python skill_learning/test_pddl_skills.py --task StowHammer --ckpt_path ./checkpoints/StowHammer --render
# MakeCoffee
python skill_learning/test_pddl_skills.py --task MakeCoffee --ckpt_path ./checkpoints/MakeCoffee --render
```

Use `--seed` to change the initial object placement. Runs with the same seed are reproducible.

### Training

Launch the main experiments: 3 tasks × 4 seeds, run as 12 parallel jobs.

```bash
bash submit_local.sh
```

Logs and checkpoints are written to `./outputs`. To use another directory, regenerate the launch scripts first:

```bash
LEAGUE_OUTPUT_DIR=/path/to/outputs python generate_scripts_local.py
```

To train a single task, or to check your setup quickly:

```bash
python skill_learning/train_pddl_skills.py --task PegInHole --log_dir ./outputs/peg   # full run
python skill_learning/train_pddl_skills.py --task PegInHole --debug                   # tiny smoke test
```

A full run appends `_#<SLURM_JOB_ID>_<PID>` to `--log_dir`, e.g. `./outputs/peg_#0_12345`. To resume an interrupted run, pass `--resume_dir <previous log dir>`. To test a trained model, pass its log directory as `--ckpt_path`.

## Code Structure

```
skill_learning/
  train_pddl_skills.py      # training entry point
  test_pddl_skills.py       # evaluation entry point
  *_pddl.py                 # per-domain operators, predicates and goals
  tools/                    # planner, skill learner, SAC trainer, replay buffer
robosuite_task_zoo/
  environments/             # robosuite simulation environments
  models/                   # object/arena assets (downloaded)
```

## Citation

If you find this project useful for your research, please cite:

```bibtex
@article{cheng2023league,
  title={LEAGUE: Guided Skill Learning and Abstraction for Long-Horizon Manipulation},
  author={Cheng, Shuo and Xu, Danfei},
  journal={IEEE Robotics and Automation Letters},
  year={2023}
}
```

## Acknowledgements

Parts of the code are adapted from [LOFT](https://github.com/ronuchit/LOFT_IROS_2021) and [RLkit](https://github.com/rail-berkeley/rlkit). Thanks to the authors for open-sourcing their great work!
