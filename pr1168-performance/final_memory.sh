#!/bin/bash
set -euo pipefail
base=/scratch/gpfs/CSD/manaurer/pr1168-performance
root=/scratch/gpfs/CSD/manaurer/gkeyll/code/gkeyll_gpu3/gkeyll
export LD_LIBRARY_PATH="$base/v10:$root/cuda-build/gyrokinetic:$root/cuda-build/core:$root/cuda-build/vlasov:$root/cuda-build/moments:${LD_LIBRARY_PATH:-}"
mkdir -p "$base/final-gpu-memory"
cd "$base/final-gpu-memory"
ln -sfn "$root/gyrokinetic" gyrokinetic
ln -sfn "$root/core" core
/usr/bin/time -v timeout 1000s mpirun -np 1 compute-sanitizer --tool memcheck --leak-check full --error-exitcode 99 \
 /scratch/gpfs/CSD/manaurer/pr1168-c67-optimized-solver -g -x2 -y4 -s2 -o compression=0.98,diagnostics=1 > run.log 2>&1
