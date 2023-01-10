#!/bin/bash

bash exp_local/PegInHole_#1002.sh > PegInHole_#1002_stdout.txt 2> PegInHole_#1002_stderr.txt &
bash exp_local/PegInHole_#1200.sh > PegInHole_#1200_stdout.txt 2> PegInHole_#1200_stderr.txt &
bash exp_local/HammerPlace_#1002.sh > HammerPlace_#1002_stdout.txt 2> HammerPlace_#1002_stderr.txt &
bash exp_local/HammerPlace_#1200.sh > HammerPlace_#1200_stdout.txt 2> HammerPlace_#1200_stderr.txt &
bash exp_local/ServeCoffee_#1002.sh > ServeCoffee_#1002_stdout.txt 2> ServeCoffee_#1002_stderr.txt &
bash exp_local/ServeCoffee_#1200.sh > ServeCoffee_#1200_stdout.txt 2> ServeCoffee_#1200_stderr.txt &
