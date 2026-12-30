#!/usr/bin/env bash
# Build only in a dedicated, patched source tree prepared by prepare.py.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
work=${WORK:-"$root/work"}
src="$work/src"
out="$work/bin"
cuda=${CUDA_HOME:-/usr/local/cuda-12.9}
export PATH="$cuda/bin:$PATH"
jobs=${JOBS:-4}
mkdir -p "$out" "$work/build"
[[ "$work" == /* && "$work" != *" "* ]] || { echo "Use an absolute WORK path without spaces" >&2; exit 2; }
flags=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=70)
build_qwen() {
    local engine="$src/$1/engine" dir="$work/build/$1"
    cmake -S "$engine" -B "$dir" "${flags[@]}" -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_BUILD_BRIDGE=OFF -DSTRATA_BUILD_HY4=OFF -DSTRATA_BUILD_HY4_FLASH=OFF -DSTRATA_BUILD_LING32=OFF -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_Q4S=ON
    cmake --build "$dir" --target strata -j "$jobs"
    if [[ "$1" == qwen-gyro ]]; then
        python3 "$root/scripts/link-gyro.py" "$engine" "$dir" "$out/$1"
    else
        cp "$dir/strata" "$out/$1"
    fi
}
build_vision() {
    cmake -S "$src/qwen-api/terminal/tools/vision" -B "$work/build/vision" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_CUDA=OFF -DSTRATA_PORTABLE=OFF
    cmake --build "$work/build/vision" --target strata-vision -j "$jobs"
    cp "$work/build/vision/bin/strata-vision" "$out/strata-vision"
}
case "${1:-all}" in
    qwen-gsq|qwen-gyro) build_qwen "$1" ;;
    all) build_qwen qwen-gsq; build_qwen qwen-gyro ;;
    *) echo "Expected all, qwen-gsq or qwen-gyro" >&2; exit 2 ;;
esac
build_vision
