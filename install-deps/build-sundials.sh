#!/usr/bin/env bash
# Build the pinned dee_fixes2 revision unless SUNDIALS_REF specifies another commit.
set -euo pipefail
source "${GKYL_BUILD_OPTS:-./build-opts.sh}"
: "${SUNDIALS_REF:=bd01b59170f371e1fc713d07413c74705267fbe2}"
: "${SUNDIALS_MPI:=no}"
: "${SUNDIALS_LAPACK:=yes}"
: "${SUNDIALS_JOBS:=}"

src="$GKYLSOFT/dep_src/sundials"
install_dir="$GKYLSOFT/sundials_install"
if [[ "$DOWNLOAD_PKGS" == yes ]]; then
  rm -rf "$src"
  mkdir -p "$src"
  git -C "$src" init
  git -C "$src" remote add origin https://github.com/LLNL/sundials.git
  git -C "$src" fetch --depth 1 origin "$SUNDIALS_REF"
  git -C "$src" checkout --detach FETCH_HEAD
fi
if [[ "$BUILD_PKGS" != yes ]]; then exit 0; fi
[[ "$(git -C "$src" rev-parse HEAD)" == "$SUNDIALS_REF" ]]

if [[ -z "$SUNDIALS_JOBS" ]]; then
  if [[ "$(uname -s)" == Darwin ]]; then
    sundials_cpus=$(sysctl -n hw.physicalcpu)
  else
    sundials_cpus=$(getconf _NPROCESSORS_ONLN)
  fi
  SUNDIALS_JOBS=$((sundials_cpus > 1 ? sundials_cpus / 2 : 1))
fi
opts=(-DCMAKE_INSTALL_PREFIX="$install_dir" -DCMAKE_INSTALL_LIBDIR=lib
  -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX"
  -DSUNDIALS_PRECISION=double -DSUNDIALS_INDEX_SIZE=64
  -DBUILD_SHARED_LIBS=ON -DBUILD_STATIC_LIBS=OFF
  -DBUILD_ARKODE=ON -DBUILD_CVODE=OFF -DBUILD_CVODES=OFF
  -DBUILD_IDA=OFF -DBUILD_IDAS=OFF -DBUILD_KINSOL=OFF
  -DEXAMPLES_ENABLE_C=OFF -DEXAMPLES_ENABLE_CXX=OFF
  -DSUNDIALS_ENABLE_MPI=OFF -DSUNDIALS_ENABLE_LAPACK=OFF)
if [[ "$SUNDIALS_MPI" == yes ]]; then
  opts+=(-DSUNDIALS_ENABLE_MPI=ON -DMPI_C_COMPILER="$MPICC")
fi
if [[ "$SUNDIALS_LAPACK" == yes ]]; then
  opts+=(-DSUNDIALS_ENABLE_LAPACK=ON)
  if [[ "$(uname -s)" == Darwin ]]; then
    # Accelerate uses the standard lowercase/single-underscore BLAS ABI.
    # Specifying it avoids requiring a Fortran (and MPI Fortran) compiler.
    opts+=(-DBLA_VENDOR=Apple -DSUNDIALS_LAPACK_CASE=LOWER
      -DSUNDIALS_LAPACK_UNDERSCORES=ONE)
  elif [[ -n "${LAPACK_LIBRARIES:-}" ]]; then
    opts+=(-DLAPACK_LIBRARIES="$LAPACK_LIBRARIES")
  fi
fi
cmake -S "$src" -B "$src/build-gkeyll" "${opts[@]}"
cmake --build "$src/build-gkeyll" --parallel "$SUNDIALS_JOBS"
cmake --install "$src/build-gkeyll"
printf '%s\n' "$SUNDIALS_REF" > "$install_dir/gkeyll-sundials-revision.txt"
ln -sfn "$install_dir" "$GKYLSOFT/sundials"
