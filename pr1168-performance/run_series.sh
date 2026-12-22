#!/bin/bash
# Apply reviewed snapshots sequentially; never rebuild during a benchmark allocation.
set -euo pipefail
module load nvhpc/26.5 openmpi/nvhpc-26.5/5.0.10 cudatoolkit/13.3
root=/scratch/gpfs/CSD/manaurer/gkeyll/code/gkeyll_gpu3/gkeyll
base=/scratch/gpfs/CSD/manaurer/pr1168-performance
for version in "$@"; do
  previous=$(printf 'v%02d' "$((10#${version#v}-1))")
  cd "$root"
  tar -xf "$base/$version-sources.tar"
  make -j12 ARCH_FLAGS=-march=x86-64-v3 cuda-build/gyrokinetic/creg/rt_gk_multib_asdex_2x2v_p1 > "$base/$version-build.log" 2>&1
  if [ "$version" = v05 ]; then
    make -j12 ARCH_FLAGS=-march=x86-64-v3 cuda-build/gyrokinetic/creg/rt_gk_geometry_surface_io >> "$base/$version-build.log" 2>&1
  fi
  mkdir -p "$base/$version"
  cp --reflink=auto cuda-build/gyrokinetic/libg0gyrokinetic.so "$base/$version/"
  sha256sum "$base/$version/libg0gyrokinetic.so" > "$base/$version/library.sha256"
  salloc -N1 --ntasks=3 --gres=gpu:3 --mem-per-cpu=16G -t 00:40:00 python3 "$base/gpu_job.py" "$previous" "$version"
done
