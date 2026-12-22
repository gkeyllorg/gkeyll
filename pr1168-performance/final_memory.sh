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
 /scratch/gpfs/CSD/manaurer/pr1168-c67-two-step-solver -g -x2 -y4 -s2 -o compression=0.98,diagnostics=1 > run.log 2>&1

# Check completed updates explicitly: accepting -s2 alone does not prove two updates ran.
python3 - <<'CHECK'
from pathlib import Path
import re
text=Path('run.log').read_text()
assert re.findall(r'OPTIMIZED_SOLVER step=(\d+) success=1',text)==['1','2']
assert 'ERROR SUMMARY: 0 errors' in text
assert 'LEAK SUMMARY: 0 bytes leaked in 0 allocations' in text
assert 'Exit status: 0' in text
CHECK
