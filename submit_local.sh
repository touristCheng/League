#!/bin/bash

bash exp_local/PegInHole_#1.sh > PegInHole_#1_stdout.txt 2> PegInHole_#1_stderr.txt &
bash exp_local/PegInHole_#2.sh > PegInHole_#2_stdout.txt 2> PegInHole_#2_stderr.txt &
bash exp_local/PegInHole_#3.sh > PegInHole_#3_stdout.txt 2> PegInHole_#3_stderr.txt &
bash exp_local/PegInHole_#4.sh > PegInHole_#4_stdout.txt 2> PegInHole_#4_stderr.txt &
bash exp_local/HammerPlace_#1.sh > HammerPlace_#1_stdout.txt 2> HammerPlace_#1_stderr.txt &
bash exp_local/HammerPlace_#2.sh > HammerPlace_#2_stdout.txt 2> HammerPlace_#2_stderr.txt &
bash exp_local/HammerPlace_#3.sh > HammerPlace_#3_stdout.txt 2> HammerPlace_#3_stderr.txt &
bash exp_local/HammerPlace_#4.sh > HammerPlace_#4_stdout.txt 2> HammerPlace_#4_stderr.txt &
bash exp_local/ServeCoffee_#1.sh > ServeCoffee_#1_stdout.txt 2> ServeCoffee_#1_stderr.txt &
bash exp_local/ServeCoffee_#2.sh > ServeCoffee_#2_stdout.txt 2> ServeCoffee_#2_stderr.txt &
bash exp_local/ServeCoffee_#3.sh > ServeCoffee_#3_stdout.txt 2> ServeCoffee_#3_stderr.txt &
bash exp_local/ServeCoffee_#4.sh > ServeCoffee_#4_stdout.txt 2> ServeCoffee_#4_stderr.txt &
