#!/bin/bash
# All experiments of the paper, one after another on one GPU.
set -e
cd "$(dirname "$0")"
mkdir -p logs
python prepare_data.py d1 d2
for job in "d1 full 0" "d1 full 1" "d1 full 2" "d2 full 0" "d2 full 1" "d2 full 2" \
           "d1 noprior 0" "d1 noctx 0" "d1 prior 0" "d2 prior 0"; do
  set -- $job
  python -W ignore domflock.py $1 $2 $3 > logs/$1_$2_s$3.log 2>&1
done
python evaluate.py
python accumulate.py
