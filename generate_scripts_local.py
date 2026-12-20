import os
import os.path as osp

# root directory for training outputs; override with LEAGUE_OUTPUT_DIR
output_prefix = os.environ.get("LEAGUE_OUTPUT_DIR", "./outputs")

task_vars = ["PegInHole", "StowHammer", "MakeCoffee"]
seeds = [1, 2, 3, 4]
exp_name = "LearnAllStableMainExp"
folder_name = "exp_local"


base_2 = "#!/bin/bash\n\n" \
         "seed={}\n" \
         "task={}\n" \
         "source source.rc\n" \
         "save_dir={}\n"


base_3 = "python3 -u skill_learning/train_pddl_skills.py " \
         "--log_dir $save_dir " \
         "--task $task " \
         "--batch_size 1024 " \
         "--num_expl_steps_per_train_loop 3000 " \
         "--min_num_steps_before_training 6000 " \
         "--max_rounds 2000 " \
         "--save_snapshot_freq 30 " \
         "--planner_update_freq 5 " \
         "--save_model_freq 5 " \
         "--num_eval 5 " \
         "--seed $seed " \
         "--score_thresh 0.8"


def generate():
	os.makedirs(folder_name, exist_ok=True)
	submit_bs = open("./submit_local.sh", "w+")
	submit_bs.writelines("#!/bin/bash\n\n")

	for task in task_vars:
		for seed in seeds:
			task_seed_name = "{}_#{}".format(task, seed)

			bs_name = "{}/{}.sh".format(folder_name, task_seed_name)
			local_bs = open(bs_name, "w+")

			flag = "{}_{}_++++".format(exp_name, task_seed_name)
			save_dir = osp.join(output_prefix, flag)

			local_bs.writelines(base_2.format(seed, task, save_dir))
			local_bs.writelines(base_3)
			submit_bs.writelines("bash {} > {}_stdout.txt 2> {}_stderr.txt &\n".format(bs_name,
			                                                                           task_seed_name,
			                                                                           task_seed_name))

generate()
