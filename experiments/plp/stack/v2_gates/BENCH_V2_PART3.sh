#!/usr/bin/env bash
# BENCH_V2_PART3.sh - REAL IS above hiz measurement (Part 3).
#
# Ne does: dalganin is tipini (BR5/BR6/BR7 the instance, wave arguments,
# config A and B, FIXED is: --iters1/--iters2) uc from the path kosar and SAME isin
# duvar the durationni olcer:
#   1) CPU  : v2 --v2-eval batch,    CPUP process paralel (varsayilan 20)
#   2) GPU-T: v2gpu --v2-eval gpu,      K process (MPS), Part 2 the kernel (thread/leaf)
#   3) GPU-W: v2gpu --v2-eval gpu-warp, K process (MPS), Part 3 the kernel (warp/leaf)
# Each GPU isinin the JSON CPU isinin with the JSON BIT-EQUAL must be ("time_s" excluding);
# equal olmayan single is bile if present sonuc INVALID is counted.
NO writes to current files: everything stays under /tmp.
#
# Usage (bash with):
#   bash BENCH_V2_PART3.sh <frozen plp_stack_val.cpp> <plp_common.hpp> \
#        <V2_PART1.patch> <V2_PART2.patch> <V2_PART3.patch> \
#        <plp_rollout_core.h> <plp_rollout_warp.h> <plp_rollout_gpu.cu> \
#        <instances_full_dir>
# Ortam variables:
#   NPER=16      CLASS prefix instance (BR5_001..BR5_016, BR6_..., BR7_...) -> 3*NPER is
#   IT=9         --iters1/--iters2 (fixed is; wave kosullarina yakin)
#   CPUP=20      CPU in the run paralel process
#   K=48         GPU the in the run paralel process (MPS istemci limit 48)
#   OLD=1        GPU-T (Part 2 the kernel) kosusunu da yap (0: atla)
#   JOB_TIMEOUT=3600   is prefix upper bound (s)
#   ARCH=sm_121  CUDA_HOME=/usr/local/cuda-13.0
set -u
if [ "$#" -ne 9 ]; then echo "ABORT: 9 arguman required (bkz. Usage)"; exit 2; fi
abs() { case "$1" in /*) printf '%s\n' "$1";; *) printf '%s\n' "$PWD/$1";; esac; }
SRC="$(abs "$1")"; COMMON="$(abs "$2")"; P1="$(abs "$3")"; P2="$(abs "$4")"; P3="$(abs "$5")"
CORE_H="$(abs "$6")"; WARP_H="$(abs "$7")"; GPU_CU="$(abs "$8")"; INST="$(abs "$9")"
for f in "$SRC" "$COMMON" "$P1" "$P2" "$P3" "$CORE_H" "$WARP_H" "$GPU_CU"; do
  [ -f "$f" ] || { echo "ABORT: file missing: $f"; exit 2; }
done
[ -d "$INST" ] || { echo "ABORT: instance directoryi missing: $INST"; exit 2; }
NPER="${NPER:-16}"; IT="${IT:-9}"; CPUP="${CPUP:-20}"; K="${K:-48}"; OLD="${OLD:-1}"
JOB_TIMEOUT="${JOB_TIMEOUT:-3600}"; ARCH="${ARCH:-sm_121}"
if [ -z "${CUDA_HOME:-}" ]; then
  if [ -d /usr/local/cuda-13.0 ]; then CUDA_HOME=/usr/local/cuda-13.0; else CUDA_HOME=/usr/local/cuda; fi
fi
NVCC="$CUDA_HOME/bin/nvcc"; [ -x "$NVCC" ] || NVCC=nvcc
command -v "$NVCC" >/dev/null 2>&1 || { echo "ABORT: nvcc missing ($NVCC)"; exit 2; }

# MPS: K the process the GPU SAME SIMULTANEOUSLY being able to use for required.
if ! pgrep -f nvidia-cuda-mps-control >/dev/null 2>&1; then
  echo "ABORT: MPS is not working. Once: nvidia-cuda-mps-control -d   (when done: echo quit | nvidia-cuda-mps-control)"
  exit 2
fi
[ "$K" -le 48 ] || { echo "ABORT: K <= 48 must be (MPS istemci limit)"; exit 2; }

W="$(mktemp -d /tmp/v2p3bench.XXXXXX)"
echo "workdir: $W"
mkdir -p "$W/b/stack" "$W/b/gpu" "$W/out"
cp "$SRC" "$W/b/stack/plp_stack_v2.cpp"; cp "$COMMON" "$W/b/gpu/plp_common.hpp"
( cd "$W/b" && patch -p1 -s < "$P1" && patch -p1 -s < "$P2" && patch -p1 -s < "$P3" ) \
  || { echo "ABORT: patch zinciri cannot be applied"; exit 1; }
cp "$CORE_H" "$W/b/stack/plp_rollout_core.h"; cp "$WARP_H" "$W/b/stack/plp_rollout_warp.h"
cp "$GPU_CU" "$W/b/stack/plp_rollout_gpu.cu"
echo "v2 md5: $(md5sum "$W/b/stack/plp_stack_v2.cpp" | awk '{print $1}')  (beklenen bd3662df7c3217c3d4639adb1f5a2c28)"
g++ -O3 -std=c++17 -ffp-contract=off "$W/b/stack/plp_stack_v2.cpp" -o "$W/v2" || { echo "ABORT v2 build"; exit 1; }
$NVCC -O3 -std=c++17 -arch="$ARCH" --fmad=false -Xcompiler -ffp-contract=off \
      -c "$W/b/stack/plp_rollout_gpu.cu" -o "$W/r.o" || { echo "ABORT nvcc"; exit 1; }
g++ -O3 -std=c++17 -ffp-contract=off -DPLP_GPU -c "$W/b/stack/plp_stack_v2.cpp" -o "$W/host.o" || { echo "ABORT host"; exit 1; }
$NVCC -O3 -std=c++17 -arch="$ARCH" "$W/host.o" "$W/r.o" -o "$W/v2gpu" || { echo "ABORT link"; exit 1; }

# Is the list: inst:seed:config (wave arguments, A/B recursive)
JOBS=()
for cls in BR5 BR6 BR7; do
  for n in $(seq 1 "$NPER"); do
    i=$(printf '%s_%03d' "$cls" "$n")
    [ -f "$INST/$i.txt" ] || { echo "ABORT: instance missing: $INST/$i.txt"; exit 2; }
    s=$(( (n % 4) + 1 )); c=$([ $((n % 2)) = 0 ] && echo A || echo B)
    JOBS+=("$i:$s:$c")
  done
done
NJ=${#JOBS[@]}
echo "is count: $NJ  (BR5/BR6/BR7 x $NPER)  IT=$IT  CPUP=$CPUP  K=$K"

bargs() {
  local X
  if [ "$2" = A ]; then X="--seq-rounds 40 --seq-seed $1"; else X="--val-phases 6"; fi
  echo "--tlimit 600 --json --scoring fsr-band --emit-band 0.03 --emit-m1-floor 1.3 --archive 500 --lns-rounds 200 --lns-k 6 --lns-seed $1 --rcl-seed $1 --rcl-theta 0.05 $X --iters1 $IT --iters2 $IT --v2"
}
job() {   # tag bin mode inst:seed:cfg
  local tag="$1" bin="$2" mode="$3"
  IFS=: read -r i s c <<< "$4"
  timeout "$JOB_TIMEOUT" "$W/$bin" "$INST/$i.txt" $(bargs "$s" "$c") --v2-eval "$mode" \
    > "$W/out/${tag}_$i.json" 2> "$W/out/${tag}_$i.err"
  echo $? > "$W/out/${tag}_$i.rc"
}
export -f job bargs; export W INST IT JOB_TIMEOUT

strip() { sed -E 's/"time_s": [0-9.e+-]+//' "$1" | md5sum | awk '{print $1}'; }
runset() {   # tag bin mode par
  local tag="$1" bin="$2" mode="$3" par="$4" t0 t1 smi=""
  if command -v nvidia-smi >/dev/null 2>&1 && [ "$bin" = v2gpu ]; then
    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms 500 > "$W/out/${tag}_smi.txt" 2>/dev/null &
    smi=$!
  fi
  t0=$(date +%s.%N)
  printf '%s\n' "${JOBS[@]}" | xargs -P "$par" -I{} bash -c 'job "$1" "$2" "$3" "$4"' _ "$tag" "$bin" "$mode" {}
  t1=$(date +%s.%N)
  [ -n "$smi" ] && kill "$smi" 2>/dev/null
  echo "$t0 $t1" | awk '{printf "%.1f\n", $2-$1}' > "$W/out/${tag}.wall"
}

echo "--- 1) CPU batch, $CPUP process ---";      runset cpu  v2    batch    "$CPUP"; echo "  sure: $(cat "$W/out/cpu.wall") s"
if [ "$OLD" = 1 ]; then
echo "--- 2) GPU thread/leaf, $K process ---"; runset gput v2gpu gpu      "$K";    echo "  sure: $(cat "$W/out/gput.wall") s"
fi
echo "--- 3) GPU warp/leaf, $K process ---";   runset gpuw v2gpu gpu-warp "$K";    echo "  sure: $(cat "$W/out/gpuw.wall") s"

echo "=== ACCURACY (each GPU job == CPU job) ==="
BAD=0
for tag in gput gpuw; do
  [ -f "$W/out/${tag}.wall" ] || continue
  nb=0
  for j in "${JOBS[@]}"; do
    i="${j%%:*}"
    rc=$(cat "$W/out/${tag}_$i.rc" 2>/dev/null || echo X)
    if [ "$rc" != 0 ] || [ "$(strip "$W/out/cpu_$i.json")" != "$(strip "$W/out/${tag}_$i.json")" ]; then
      nb=$((nb+1)); echo "  $tag $i DIFFERENCE/ERROR rc=$rc $(grep -m1 FATAL "$W/out/${tag}_$i.err")"
    fi
  done
  echo "  $tag: $((NJ-nb))/$NJ is BIT-EQUAL"
  BAD=$((BAD+nb))
done
for j in "${JOBS[@]}"; do i="${j%%:*}"; [ "$(cat "$W/out/cpu_$i.rc")" = 0 ] || { echo "  cpu $i ERROR"; BAD=$((BAD+1)); }; done

echo "=== HIZ (same is, duvar the duration) ==="
sumleaves() { cat "$W/out/$1"_*.err 2>/dev/null | grep -o "$2 leaves=[0-9]*" | sed 's/.*leaves=//' | awk '{s+=$1} END{print s+0}'; }
LW=$(sumleaves gpuw "warp calls=[0-9]*")
LT=$(sumleaves gput "gpu\] calls=[0-9]*")
# nvidia-smi some cihazlarda "[N/A]" doner: only numerical rows ortalanir, missingsa "-"
avg() { [ -s "$W/out/$1_smi.txt" ] && awk '$1 ~ /^[0-9.]+$/ {s+=$1;n++} END{if(n) printf "%.0f", s/n; else print "-"}' "$W/out/$1_smi.txt" || echo "-"; }
CW=$(cat "$W/out/cpu.wall")
printf '%-28s %10s %12s %14s %8s\n' "yol" "sure(s)" "to the CPU relative" "leaf/s" "GPU%"
printf '%-28s %10s %12s %14s %8s\n' "CPU batch ($CPUP process)" "$CW" "1.00x" "$(awk -v l="$LW" -v t="$CW" 'BEGIN{printf "%.0f", l/t}')" "-"
if [ -f "$W/out/gput.wall" ]; then
  T=$(cat "$W/out/gput.wall")
  printf '%-28s %10s %12s %14s %8s\n' "GPU thread ($K process)" "$T" "$(awk -v a="$CW" -v b="$T" 'BEGIN{printf "%.2fx", a/b}')" "$(awk -v l="$LT" -v t="$T" 'BEGIN{printf "%.0f", l/t}')" "$(avg gput)"
fi
T=$(cat "$W/out/gpuw.wall")
printf '%-28s %10s %12s %14s %8s\n' "GPU warp ($K process)" "$T" "$(awk -v a="$CW" -v b="$T" 'BEGIN{printf "%.2fx", a/b}')" "$(awk -v l="$LW" -v t="$T" 'BEGIN{printf "%.0f", l/t}')" "$(avg gpuw)"
echo "total leaf (is prefix fixed): $LW"
echo "Note: versus 'CPU' ratio > 1.00x, the GPU finished the same job from the cabinet FAST."
if [ "$BAD" = 0 ]; then echo "BENCH V2-PART3: VALID (all operations bit-equal)"; else echo "BENCH V2-PART3: INVALID ($BAD is different/wrong; the durations DO NOT USE, first DIFFERENCE satirini raporla)"; fi
