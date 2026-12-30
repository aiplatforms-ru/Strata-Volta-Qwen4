#!/usr/bin/env bash
# No inference or external requests. Run inside the frontend's Python venv.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
work=${WORK:-"$root/work"}
cuda=${CUDA_HOME:-/usr/local/cuda-12.9}
export LD_LIBRARY_PATH="$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1
cd "$work/bin"
if [[ $# == 0 ]]; then set -- qwen-gsq qwen-gyro strata-vision; fi
for exe in "$@"; do
    [[ -x "$exe" ]] || { echo "Missing executable $exe" >&2; exit 1; }
    libs=$(ldd "./$exe")
    if grep -F 'not found' <<< "$libs"; then exit 1; fi
    if [[ "$exe" != strata-vision ]]; then
        cubins=$("$cuda/bin/cuobjdump" --list-elf "$exe")
        grep -q 'sm_70' <<< "$cubins" || { echo "Missing sm_70 code for $exe" >&2; exit 1; }
    fi
    sha256sum "$exe"
done
cd "$work/src/qwen-api/terminal"
python3 -m serve.server --help >/dev/null
python3 -m serve.server_dual --help >/dev/null
echo "Frontend import OK"
