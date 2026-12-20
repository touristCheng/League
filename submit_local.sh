#!/bin/bash

bash exp_local/PegInHole_#1.sh > PegInHole_#1_stdout.txt 2> PegInHole_#1_stderr.txt &
bash exp_local/PegInHole_#2.sh > PegInHole_#2_stdout.txt 2> PegInHole_#2_stderr.txt &
bash exp_local/PegInHole_#3.sh > PegInHole_#3_stdout.txt 2> PegInHole_#3_stderr.txt &
bash exp_local/PegInHole_#4.sh > PegInHole_#4_stdout.txt 2> PegInHole_#4_stderr.txt &
bash exp_local/StowHammer_#1.sh > StowHammer_#1_stdout.txt 2> StowHammer_#1_stderr.txt &
bash exp_local/StowHammer_#2.sh > StowHammer_#2_stdout.txt 2> StowHammer_#2_stderr.txt &
bash exp_local/StowHammer_#3.sh > StowHammer_#3_stdout.txt 2> StowHammer_#3_stderr.txt &
bash exp_local/StowHammer_#4.sh > StowHammer_#4_stdout.txt 2> StowHammer_#4_stderr.txt &
bash exp_local/MakeCoffee_#1.sh > MakeCoffee_#1_stdout.txt 2> MakeCoffee_#1_stderr.txt &
bash exp_local/MakeCoffee_#2.sh > MakeCoffee_#2_stdout.txt 2> MakeCoffee_#2_stderr.txt &
bash exp_local/MakeCoffee_#3.sh > MakeCoffee_#3_stdout.txt 2> MakeCoffee_#3_stderr.txt &
bash exp_local/MakeCoffee_#4.sh > MakeCoffee_#4_stdout.txt 2> MakeCoffee_#4_stderr.txt &
