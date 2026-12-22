#!/bin/bash
set -euo pipefail
module load nvhpc/26.5 openmpi/nvhpc-26.5/5.0.10 cudatoolkit/13.3
base=/scratch/gpfs/CSD/manaurer/pr1168-performance
while squeue -h -j 96310 | grep -q .; do sleep 30; done
python3 "$base/resume_groups.py" v00 v01
salloc -N1 --ntasks=3 --gres=gpu:3 --mem-per-cpu=16G -t 00:15:00 python3 "$base/gpu_job.py" v00 v01
bash "$base/run_series.sh" v02 v03 v04 v05 v06 v07 v08 v09 v10
