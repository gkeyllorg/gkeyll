#!/bin/bash
# Run only after all ten adjacent-version jobs have completed.
set -euo pipefail
module load nvhpc/26.5 openmpi/nvhpc-26.5/5.0.10 cudatoolkit/13.3
base=/scratch/gpfs/CSD/manaurer/pr1168-performance
root=/scratch/gpfs/CSD/manaurer/gkeyll/code/gkeyll_gpu3/gkeyll
python3 "$base/build_reference.py"
for pair in 'v05 v06'; do
  read -r old new <<< "$pair"
  salloc -N1 --ntasks=3 --gres=gpu:3 --mem-per-cpu=16G -t 00:30:00 \
    python3 "$base/reference_job.py" "$old" "$new"
done
salloc -N1 --ntasks=3 --gres=gpu:3 --mem-per-cpu=16G -t 00:40:00 \
  python3 "$base/gpu_job.py" v00 v10
salloc -N1 --ntasks=1 --gres=gpu:1 --mem-per-cpu=16G -t 00:20:00 \
  bash "$base/final_memory.sh"
