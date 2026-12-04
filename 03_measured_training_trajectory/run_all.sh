#!/bin/bash
# 3 depths x 5 seeds, 50 epochs, two runs at a time
cd "$(dirname "$0")"
jobs_list=()
for s in 0 1 2 3 4; do for dep in 3 2 1; do jobs_list+=("$dep $s"); done; done
printf '%s\n' "${jobs_list[@]}" | xargs -P 2 -L 1 bash -c 'python3 trajectory_experiment.py --depth $0 --seed $1 --epochs 50 > logs/d$0_s$1.log 2>&1'
echo ALLDONE
