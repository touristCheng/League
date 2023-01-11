# LEAGUE


### Guided Skill Learning and Abstraction for Long-Horizon Manipulation, CoRL 2022 [LHP](https://gjstein.github.io/corl2022wkshp-long-horizon-planning/) Workshop (Best Paper Finalist), in submission to ICRA 2023.

## Introduction
[LEAGUE](https://arxiv.org/pdf/2210.12631.pdf) is a framework that integrates symbolic planning and RL skill learning. If you find this project useful for your research, please cite:


```
@article{cheng2022guided,
  title={Guided Skill Learning and Abstraction for Long-Horizon Manipulation},
  author={Cheng, Shuo and Xu, Danfei},
  journal={arXiv preprint arXiv:2210.12631},
  year={2022}
}
```
Real-world demo:

![real_world](demo/demo.gif)


## How to Use

### Environment
* python 3.9 (Anaconda)
* Install [robosuite](https://robosuite.ai/docs/overview.html) (**version 1.3.1**) and [RLkit](https://github.com/rail-berkeley/rlkit) by following the instructions on their websites 
* ``pip install -r requirements.txt``
* Download the environment assets [here](https://drive.google.com/file/d/12tyOf1XwQci3XnEfqO2uczU47gjjea1R/view?usp=share_link) and place it under ``robosuite_task_zoo/``
* Download the pretrained checkpoints [here](https://drive.google.com/file/d/1Q21gPEdTNqmeNp0qynnb0xHBl38P0gQU/view?usp=sharing) and place it under the project folder

### Testing
* HammerPlace: ``python skill_learning/test_pddl_skills.py --task HammerPlace --ckpt_path ./checkpoints/HammerPlace``
* PegInHole: ``python skill_learning/test_pddl_skills.py --task PegInHole --ckpt_path ./checkpoints/PegInHole``
* MakeCoffee: ``python skill_learning/test_pddl_skills.py --task ServeCoffee --ckpt_path ./checkpoints/ServeCoffee``


### Training
* ``bash submit_local.sh``

### Acknowledgements
Part of the code is modified from [LOFT](https://github.com/ronuchit/LOFT_IROS_2021) and [RLkit](https://github.com/rail-berkeley/rlkit), thanks the authors for open-sourcing the great works!