#!/bin/bash

seed=10
task=HammerPlace
source source.rc
save_dir=/mnt/data2/outputs//LearnAllStableMainExp_HammerPlace_#10_++netsize+entropy
python3 -u skill_learning/train_pddl_skills.py --log_dir $save_dir --task $task --batch_size 1024 --num_expl_steps_per_train_loop 3000 --min_num_steps_before_training 6000 --max_rounds 2000 --save_snapshot_freq 30 --planner_update_freq 5 --save_model_freq 5 --num_eval 5 --seed $seed --score_thresh 0.8 --use_entropy_tuning