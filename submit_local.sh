#!/bin/bash

bash exp_local/PegInHole_#111.sh > PegInHole_#111_stdout.txt 2> PegInHole_#111_stderr.txt &
bash exp_local/PegInHole_#222.sh > PegInHole_#222_stdout.txt 2> PegInHole_#222_stderr.txt &
bash exp_local/HammerPlace_#111.sh > HammerPlace_#111_stdout.txt 2> HammerPlace_#111_stderr.txt &
bash exp_local/HammerPlace_#222.sh > HammerPlace_#222_stdout.txt 2> HammerPlace_#222_stderr.txt &
bash exp_local/ServeCoffee_#111.sh > ServeCoffee_#111_stdout.txt 2> ServeCoffee_#111_stderr.txt &
bash exp_local/ServeCoffee_#222.sh > ServeCoffee_#222_stdout.txt 2> ServeCoffee_#222_stderr.txt &
