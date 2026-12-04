#!/usr/bin/env bash
set -e

CUDA_VISIBLE_DEVICES=1 python3 project_training_trial_10_30.py > logs_10_30.txt 2>&1 &
PID1=$!

#CUDA_VISIBLE_DEVICES=1 python3 project_training_trial_ld_10.py > logs_ld_10.txt 2>&1 &
#PID2=$!

#CUDA_VISIBLE_DEVICES=2 python3 project_training_trial_sd_5.py > logs_sd_5.txt 2>&1 &
#PID3=$!

#CUDA_VISIBLE_DEVICES=3 python3 project_training_trial_ld_5.py > logs_ld_5.txt 2>&1 &
#PID4=$!

wait $PID1
#wait $PID2
#wait $PID3
#wait $PID4


