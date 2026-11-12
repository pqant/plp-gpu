#!/usr/bin/env bash
# GATE_V2_PART3.sh - V2 Part 3 (warp-per-leaf rollout) the gate.
# Frozen from the source starts; Part 1, Part 2, Part 3 the patch SEQUENTIALLY
# /tmp under gecici directoryde applies, new/degisen files copies, are reported,
# kosar. NO CURRENT TO THE FILE DOES NOT WRITE.
#
# Usage (bash with cagir):
#   bash GATE_V2_PART3.sh <frozen plp_stack_val.cpp> <plp_common.hpp> \
#        <V2_PART1.patch> <V2_PART2.patch> <V2_PART3.patch> \
#        <plp_rollout_core.h> <plp_rollout_warp.h> <plp_rollout_gpu.cu (Part 3)> \
#        <instances_full_dir>
# Ortam variables:
#   GPU=1          GPU the gateni da kos (nvcc + GPU gerekir). Varsayilan 0.
#   ARCH=sm_121    nvcc hedef mimari (GB10)
#   CUDA_HOME=/usr/local/cuda-13.0   (missingsa /usr/local/cuda denenir)
#   P=4  IT=9  EFF=128
#   CASES_STR="BR5_001:2:A BR7_003:2:B"   (instance:seed:config)
#
# Gates (in the JSON "time_s" excluding BIT-EQUAL; *-check the modes each yapragi
# engine's own fonksiyonlariyla bit-bit compares, first farkta FATAL + exit 5):
#   A   frozen source (FMA closed) == v2 (new flags closed)        [regresyon]
#   G   v2 CPU build FMA with derlenirse FATAL + exit 4                    [host protection]
#   D/E --v2 batch / batch-reverse == --v2 inline                         [regresyon]
#   H   core == batch ; H2 core-check 0 difference + JSON == batch              [Part 2 regresyon]
#   W   warp == batch ; W2 warp-check 0 difference + JSON == batch              [Part 3, CPU emulasyonu]
#   --- GPU=1 then ---
#   GI  gpu init "fma_guard=ok" ; GD --fmad=true cihaz kodu FATAL
#   G2  gpu-check 0 difference ; G3 gpu == batch                                [Part 2 regresyon]
#   GW2 gpu-warp-check 0 difference + JSON == batch ; GW3 gpu-warp == batch     [Part 3]
#   GT  (bilgi) same vaka duvar the durations: batch / core / gpu / gpu-warp
set -u
if [ "$#" -ne 9 ]; then echo "ABORT: 9 arguman required (bkz. Usage)"; exit 2; fi
# relative the paths absolute yap (script asagida baska directorylere cd does)
abs() { case "$1" in /*) printf '%s\n' "$1";; *) printf '%s\n' "$PWD/$1";; esac; }
SRC="$(abs "$1")"; COMMON="$(abs "$2")"; P1="$(abs "$3")"; P2="$(abs "$4")"; P3="$(abs "$5")"
CORE_H="$(abs "$6")"; WARP_H="$(abs "$7")"; GPU_CU="$(abs "$8")"; INST="$(abs "$9")"
for f in "$SRC" "$COMMON" "$P1" "$P2" "$P3" "$CORE_H" "$WARP_H" "$GPU_CU"; do
  [ -f "$f" ] || { echo "ABORT: file missing: $f"; exit 2; }
done
[ -d "$INST" ] || { echo "ABORT: instance directoryi missing: $INST"; exit 2; }
P="${P:-4}"; IT="${IT:-9}"; EFF="${EFF:-128}"; GPU="${GPU:-0}"
ARCH="${ARCH:-sm_121}"
if [ -z "${CUDA_HOME:-}" ]; then
  if [ -d /usr/local/cuda-13.0 ]; then CUDA_HOME=/usr/local/cuda-13.0; else CUDA_HOME=/usr/local/cuda; fi
fi
W="$(mktemp -d /tmp/v2p3gate.XXXXXX)"
echo "workdir: $W"
echo "g++: $(g++ --version | head -1)"
mkdir -p "$W/a/stack" "$W/a/gpu" "$W/b/stack" "$W/b/gpu" "$W/out"
cp "$SRC" "$W/a/stack/plp_stack_val.cpp"; cp "$COMMON" "$W/a/gpu/plp_common.hpp"
cp "$SRC" "$W/b/stack/plp_stack_v2.cpp";  cp "$COMMON" "$W/b/gpu/plp_common.hpp"
echo "frozen source md5: $(md5sum "$SRC" | awk '{print $1}')  (beklenen 92884a3472f28b9d47fb9f716e8ec431)"
( cd "$W/b" && patch -p1 -s < "$P1" ) || { echo "ABORT: PART1 patch cannot be applied"; exit 1; }
echo "PART1 after v2 md5: $(md5sum "$W/b/stack/plp_stack_v2.cpp" | awk '{print $1}')  (beklenen cd19265dd4debe6eef3bf050daba1814)"
( cd "$W/b" && patch -p1 --dry-run < "$P2" >/dev/null && patch -p1 -s < "$P2" ) || { echo "ABORT: PART2 patch cannot be applied"; exit 1; }
echo "PART2 after v2 md5: $(md5sum "$W/b/stack/plp_stack_v2.cpp" | awk '{print $1}')  (beklenen ef34cc472c62ebb5f62ced83e53b2f49)"
( cd "$W/b" && patch -p1 --dry-run < "$P3" >/dev/null && patch -p1 -s < "$P3" ) || { echo "ABORT: PART3 patch cannot be applied"; exit 1; }
cp "$CORE_H" "$W/b/stack/plp_rollout_core.h"; cp "$WARP_H" "$W/b/stack/plp_rollout_warp.h"
cp "$GPU_CU" "$W/b/stack/plp_rollout_gpu.cu"
echo "PART3 after md5:"
echo "  plp_stack_v2.cpp   $(md5sum "$W/b/stack/plp_stack_v2.cpp" | awk '{print $1}')  (beklenen bd3662df7c3217c3d4639adb1f5a2c28)"
echo "  plp_rollout_core.h $(md5sum "$W/b/stack/plp_rollout_core.h" | awk '{print $1}')  (beklenen 4df958ed1ce5e097010cc60533611305)"
echo "  plp_rollout_warp.h $(md5sum "$W/b/stack/plp_rollout_warp.h" | awk '{print $1}')  (beklenen 837b53a57b2aa8ef6820e104d3a83381)"
echo "  plp_rollout_gpu.cu $(md5sum "$W/b/stack/plp_rollout_gpu.cu" | awk '{print $1}')  (beklenen 24e2664b95098ccecd0a37f896129ba6)"
g++ -O3 -std=c++17 -ffp-contract=off "$W/a/stack/plp_stack_val.cpp" -o "$W/frozen" || { echo "ABORT frozen build"; exit 1; }
g++ -O3 -std=c++17 -ffp-contract=off "$W/b/stack/plp_stack_v2.cpp" -o "$W/v2" || { echo "ABORT v2 build"; exit 1; }
g++ -O3 -std=c++17 "$W/b/stack/plp_stack_v2.cpp" -o "$W/v2_fma" || { echo "ABORT v2(fma) build"; exit 1; }
if [ "$GPU" = 1 ]; then
  NVCC="$CUDA_HOME/bin/nvcc"; [ -x "$NVCC" ] || NVCC=nvcc
  echo "nvcc: $($NVCC --version | tail -1)"
  $NVCC -O3 -std=c++17 -arch="$ARCH" --fmad=false -Xcompiler -ffp-contract=off -Xptxas -v \
        -c "$W/b/stack/plp_rollout_gpu.cu" -o "$W/r.o" 2> "$W/out/ptxas.txt" \
        || { echo "ABORT nvcc (fmad=false)"; cat "$W/out/ptxas.txt"; exit 1; }
  grep -A2 "k_evalE" "$W/out/ptxas.txt" | grep -E "registers|stack frame" | sed 's/^/  ptxas k_eval : /'
  grep -A2 "k_evalwE" "$W/out/ptxas.txt" | grep -E "registers|stack frame" | sed 's/^/  ptxas k_evalw: /'
  g++ -O3 -std=c++17 -ffp-contract=off -DPLP_GPU -c "$W/b/stack/plp_stack_v2.cpp" -o "$W/host.o" \
      || { echo "ABORT gpu host compile"; exit 1; }
  $NVCC -O3 -std=c++17 -arch="$ARCH" "$W/host.o" "$W/r.o" -o "$W/v2gpu" || { echo "ABORT gpu link"; exit 1; }
  $NVCC -O3 -std=c++17 -arch="$ARCH" --fmad=true -Xcompiler -ffp-contract=off \
        -c "$W/b/stack/plp_rollout_gpu.cu" -o "$W/r_fma.o" || { echo "ABORT nvcc (fmad=true)"; exit 1; }
  $NVCC -O3 -std=c++17 -arch="$ARCH" "$W/host.o" "$W/r_fma.o" -o "$W/v2gpu_fma" || { echo "ABORT gpu(fma) link"; exit 1; }
  if ldd "$W/v2gpu" 2>/dev/null | grep -q libcudart; then echo "UYARI: cudart dinamik connected"; else echo "cudart: static (beklenen)"; fi
fi

DEF="BR5_001:2:A BR7_003:2:B BR6_005:3:A BR5_017:4:B BR6_010:1:B BR7_020:4:A BR5_042:1:A BR7_064:3:B"
CASES="${CASES_STR:-$DEF}"

strip() { sed -E 's/"time_s": [0-9.e+-]+//' "$1" | md5sum | awk '{print $1}'; }
args() {
  local X
  if [ "$2" = A ]; then X="--seq-rounds 40 --seq-seed $1"; else X="--val-phases 6"; fi
  echo "--tlimit 600 --json --scoring fsr-band --emit-band 0.03 --emit-m1-floor 1.3 --archive 500 --lns-rounds 200 --lns-k 6 --lns-seed $1 --rcl-seed $1 --rcl-theta 0.05 $X"
}
runone() {   # tag bin inst extra...  (exit code saved to .rc)
  local tag="$1" bin="$2" i="$3"; shift 3
  local t0 t1
  t0=$(date +%s.%N)
  "$W/$bin" "$INST/$i.txt" "$@" > "$W/out/${tag}_$i.json" 2> "$W/out/${tag}_$i.err"
  echo $? > "$W/out/${tag}_$i.rc"
  t1=$(date +%s.%N)
  echo "$t0 $t1" | awk '{printf "%.2f\n", $2-$1}' > "$W/out/${tag}_$i.sec"
}
case_main() {
  IFS=: read -r i s c <<< "$1"
  A="$(args "$s" "$c")"
  runone fz   frozen "$i" $A --debug-effort "$EFF"
  runone v2fz v2     "$i" $A --debug-effort "$EFF"
  B="$A --iters1 $IT --iters2 $IT --v2"
  runone inl  v2 "$i" $B
  runone bat  v2 "$i" $B --v2-eval batch
  runone rev  v2 "$i" $B --v2-eval batch-reverse
  runone core v2 "$i" $B --v2-eval core
  runone chk  v2 "$i" $B --v2-eval core-check
  runone warp v2 "$i" $B --v2-eval warp
  runone wchk v2 "$i" $B --v2-eval warp-check
  if [ "$GPU" = 1 ]; then
    runone gpu     v2gpu "$i" $B --v2-eval gpu
    runone gpuchk  v2gpu "$i" $B --v2-eval gpu-check
    runone gpuw    v2gpu "$i" $B --v2-eval gpu-warp
    runone gpuwchk v2gpu "$i" $B --v2-eval gpu-warp-check
  fi
}
export -f case_main runone args strip; export W INST IT EFF GPU
# GPU the runs same the GPU paylasir; GPU=1 iken P=1 is recommended (sure measurement de temiz olur)
printf '%s\n' $CASES | xargs -P "$P" -I{} bash -c 'case_main "$1"' _ {}

N=0; FAILS=0
pass() { N=$((N+1)); echo "$1 PASS"; }
fail() { N=$((N+1)); FAILS=$((FAILS+1)); echo "$1 FAIL ($2)"; }
eqj() {   # gate x y inst
  local g="$1" x="$2" y="$3" i="$4"
  if [ ! -s "$W/out/${x}_$i.json" ] || [ ! -s "$W/out/${y}_$i.json" ]; then fail "$g $i" "missing Output: $(tail -1 "$W/out/${x}_$i.err" 2>/dev/null) | $(tail -1 "$W/out/${y}_$i.err" 2>/dev/null)"; return; fi
  if [ "$(strip "$W/out/${x}_$i.json")" = "$(strip "$W/out/${y}_$i.json")" ]; then pass "$g $i"; else fail "$g $i" "$x != $y"; fi
}
chkmode() {   # gate tag inst mode
  local g="$1" t="$2" i="$3" m="$4" rc
  rc=$(cat "$W/out/${t}_$i.rc" 2>/dev/null || echo X)
  if [ "$rc" != 0 ]; then fail "$g $i" "exit=$rc: $(grep -m1 FATAL "$W/out/${t}_$i.err")"; return; fi
  if grep -q "\[v2check\] mode=$m leaves_compared=[1-9][0-9]* mismatches=0" "$W/out/${t}_$i.err"; then
    echo "  $g $i $(grep -o 'leaves_compared=[0-9]*' "$W/out/${t}_$i.err")"; pass "$g $i"
  else fail "$g $i" "v2check the line missing"; fi
}
echo "=== RESULTS ==="
"$W/v2_fma" "$INST/BR5_001.txt" --tlimit 1 --json > /dev/null 2> "$W/out/g.err"; GX=$?
if [ "$GX" = 4 ] && grep -q "FATAL: built with FP contraction" "$W/out/g.err"; then pass "G host-protection"; else fail "G host-protection" "exit=$GX"; fi
if [ "$GPU" = 1 ]; then
  "$W/v2gpu" "$INST/BR5_001.txt" --tlimit 1 --json --v2 --v2-eval gpu --debug-effort 2 > /dev/null 2> "$W/out/gi.err"; GIX=$?
  if [ "$GIX" = 0 ] && grep -q "fma_guard=ok" "$W/out/gi.err"; then pass "GI gpu-init"; echo "  $(grep -m1 '\[v2gpu\] device' "$W/out/gi.err")"; else fail "GI gpu-init" "exit=$GIX $(grep -m1 FATAL "$W/out/gi.err")"; fi
  "$W/v2gpu_fma" "$INST/BR5_001.txt" --tlimit 1 --json --v2 --v2-eval gpu --debug-effort 2 > /dev/null 2> "$W/out/gd.err"; GDX=$?
  if [ "$GDX" != 0 ] && grep -q "device FMA contraction" "$W/out/gd.err"; then pass "GD cihaz-protection"; else fail "GD cihaz-protection" "exit=$GDX $(head -1 "$W/out/gd.err")"; fi
fi
for c in $CASES; do
  IFS=: read -r i s cf <<< "$c"
  eqj A  fz  v2fz "$i"
  eqj D  inl bat "$i"
  eqj E  inl rev "$i"
  eqj H  bat core "$i"
  chkmode H2 chk "$i" core; eqj H2j bat chk "$i"
  eqj W  bat warp "$i"
  chkmode W2 wchk "$i" warp; eqj W2j bat wchk "$i"
  if [ "$GPU" = 1 ]; then
    chkmode G2 gpuchk "$i" gpu; eqj G2j bat gpuchk "$i"
    eqj G3 bat gpu "$i"
    chkmode GW2 gpuwchk "$i" gpu-warp; eqj GW2j bat gpuwchk "$i"
    eqj GW3 bat gpuw "$i"
    printf '  GT %s sure(s): batch %s | core %s | gpu %s | gpu-warp %s | leaf %s\n' "$i" \
      "$(cat "$W/out/bat_$i.sec")" "$(cat "$W/out/core_$i.sec")" "$(cat "$W/out/gpu_$i.sec")" \
      "$(cat "$W/out/gpuw_$i.sec")" "$(grep -o 'leaves=[0-9]*' "$W/out/gpuw_$i.err" | head -1)"
  fi
done
echo "TOTAL: $N kapi, $FAILS FAIL"
[ "$FAILS" = 0 ] && echo "KAPI V2-PART3: PASS" || echo "KAPI V2-PART3: FAIL (do not use; first FAIL satirini raporla)"
