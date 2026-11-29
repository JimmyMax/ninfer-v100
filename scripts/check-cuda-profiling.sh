#!/usr/bin/env bash
# Can this host profile CUDA kernels on each card, and with which tool?
#
# Nsight Systems on this machine ships CUPTI 13.4, which covers the 4080 SUPER (sm_89) but not the
# V100 (sm_70): the injection loads, then reports `No CUDA events collected` and
# `ActivityFlushAll returned 2: CUPTI_ERROR_INVALID_DEVICE`, so every report ends with
# `SKIPPED: ... does not contain CUDA kernel data`. The bundled libcupti.so.12.9 does cover sm_70
# and clears the error, but against driver 580 it keeps only one activity record per run. Nsight
# Compute reaches sm_70 but both cards refuse it with ERR_NVGPUCTRPERM while performance counters
# stay admin-only.
#
# This probe answers the question with a fifty-launch kernel, so the answer can be re-checked after
# a driver, nsys or image change instead of being rediscovered.
#
#   scripts/check-cuda-profiling.sh                       # V100 (GPU 1, sm_70) and 4080S (GPU 0, sm_89)
#   scripts/check-cuda-profiling.sh 1:70                  # one card only
#
# Each card reports three attempts:
#   default    nsys with the CUPTI it ships (13.4 here); the number is the kernels it recorded
#   cupti12.9  nsys with NSYS_CUPTI_LIBRARY_PATH pointing at the bundled libcupti.so.12.9
#   ncu        Nsight Compute from the CUDA image; a printed metric means it was usable
#
# NINFER_GPU_ARCHS     "gpu:arch" pairs to probe (default "1:70 0:89")
# NINFER_NSYS_ROOT     nsight-systems install (default /opt/nvidia/nsight-systems/2026.3.2)
# NINFER_CUDA_IMAGE    image carrying nvcc and ncu (default nvidia/cuda:12.8.0-cudnn-devel-ubuntu24.04)
# NINFER_PROFILE_OUT   scratch and report directory (default profiles/profiler-probe)
set -uo pipefail

cd "$(dirname "$0")/.."
repo_root=$(pwd)

NSYS_ROOT=${NINFER_NSYS_ROOT:-/opt/nvidia/nsight-systems/2026.3.2}
CUDA_IMAGE=${NINFER_CUDA_IMAGE:-nvidia/cuda:12.8.0-cudnn-devel-ubuntu24.04}
GPU_ARCHS=${NINFER_GPU_ARCHS:-1:70 0:89}
OUT=${NINFER_PROFILE_OUT:-profiles/profiler-probe}
case $OUT in /*) ;; *) OUT=$repo_root/$OUT ;; esac

NSYS_LOCAL=$NSYS_ROOT/target-linux-x64/nsys
NSYS=/nsys/target-linux-x64/nsys
if [[ ! -x $NSYS_LOCAL ]]; then
  echo "check-cuda-profiling: no nsys at $NSYS_LOCAL (set NINFER_NSYS_ROOT)" >&2
  exit 2
fi

mkdir -p "$OUT"
cat >"$OUT/probe.cu" <<'EOF'
#include <cstdio>
__global__ void probe_add(float *a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] += 1.0f;
}
int main() {
  float *a = nullptr;
  if (cudaMalloc(&a, 1 << 20) != cudaSuccess) return 1;
  cudaMemset(a, 0, 1 << 20);
  for (int i = 0; i < 50; ++i) probe_add<<<256, 256>>>(a, 1 << 18);
  cudaError_t err = cudaDeviceSynchronize();
  printf("probe: %s\n", cudaGetErrorString(err));
  cudaFree(a);
  return err == cudaSuccess ? 0 : 1;
}
EOF

probe() {  # probe <gpu> <arch>
  local gpu=$1 arch=$2 name=gpu$1-sm$2
  local args=(--rm --gpus "device=$gpu" -v "$NSYS_ROOT:/nsys:ro" -v "$OUT:/out")
  echo
  echo "== GPU $gpu, sm_$arch"

  docker run "${args[@]}" "$CUDA_IMAGE" bash -lc "
    nvcc -o /out/$name /out/probe.cu -arch=sm_$arch >/dev/null 2>&1
    $NSYS profile -o /out/$name-default --force-overwrite true /out/$name >/dev/null 2>&1
    mkdir -p /out/cupti129
    ln -sf /nsys/target-linux-x64/libcupti.so.12.9 /out/cupti129/libcupti.so.12.9
    NSYS_CUPTI_LIBRARY_PATH=/out/cupti129 $NSYS profile -o /out/$name-129 --force-overwrite true /out/$name >/dev/null 2>&1
  " >/dev/null 2>&1

  local attempt rep count
  for attempt in default 129; do
    rep=/out/$name-$attempt.nsys-rep
    count=$(docker run "${args[@]}" "$CUDA_IMAGE" bash -lc \
      "$NSYS stats --report cuda_gpu_kern_sum $rep 2>&1 | awk '/SKIPPED/ {print \"none\"; f=1} /probe_add/ {print \$3; f=1} END {if (!f) print \"none\"}'" \
      2>/dev/null | tail -1)
    [[ -n $count ]] || count=none
    printf '   %-10s kernels recorded: %s\n' "$attempt" "$count"
  done

  local ncu
  ncu=$(docker run "${args[@]}" "$CUDA_IMAGE" bash -lc \
    "ncu --metrics gpu__time_duration.sum --kernel-name probe_add --launch-count 1 /out/$name 2>&1 | grep -oE 'ERR_[A-Z_]+' | head -1" \
    2>/dev/null | tail -1)
  printf '   %-10s %s\n' ncu "${ncu:-usable (a duration metric was printed)}"
}

for pair in $GPU_ARCHS; do
  probe "${pair%%:*}" "${pair##*:}"
done

echo
echo "Reports and binaries: $OUT"
echo "Read a usable card's kernel summary with: nsys stats --report cuda_gpu_kern_sum <rep>"
