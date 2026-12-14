#!/bin/bash
set -euo pipefail

source ./build-opts.sh

# Install prefix
PREFIX=$GKYLSOFT
ADAS_DIR="$GKYLSOFT/gkeyll/share"

if [[ -n "${GKEYLL_CI_ADAS_CACHE_ROOT:-}" ]]; then
  python3 "${GKEYLL_CI_ADAS_TOOL:?}" --source "${GKEYLL_CI_SOURCE:?}" \
    --root "$GKEYLL_CI_ADAS_CACHE_ROOT" --prefix "$GKYLSOFT" \
    --report "${GKEYLL_CI_ADAS_REPORT:?}"
  exit 0
fi

mkdir -p $ADAS_DIR/adas
#cd -
python3 ../gyrokinetic/data/adas/process_adas.py
rm *.dat
cp *.npy $ADAS_DIR/adas/.
mv *.npy ../gyrokinetic/data/adas/.
echo "ADAS data downloaded to $ADAS_DIR/adas"
