#!/usr/bin/env bash
# GATE_V2_PART1.sh (rev2) - V2 Part 1 (CPU) the gate. NO CURRENT TO THE FILE
# DOES NOT WRITE: resources /tmp under gecici directorye copies, orada patches,
# are reported, kosar.
#
# Usage (zsh login in the shell de bash with cagir):
#   bash GATE_V2_PART1.sh <frozen plp_stack_val.cpp> <plp_common.hpp> <V2_PART1.patch> <instances_full_dir>
# Ortam variables (optional):
#   P=4            paralel is count
#   IT=10          --iters1/--iters2 value (gates B-E)
#   EFF=128        --debug-effort value (kapi A, A2)
#   CASES_STR="BR5_001:2:A BR7_003:2:B"   vaka the list (instance:seed:config)
#   SKIP_STRESS=1  kapi the B atla
#   FROZEN_BIN=/yol/plp_stack_val   dalgadaki REAL frozen binary (kapi A2)
#
# REV2 NOTE (FMA): aarch64 GCC, -std=c++17 with bile varsayilan as
# -ffp-contract=fast kullanir; a*b+c islemlerinin to the FMA birlestirilip
# that it is not merged to inlining and derleyici surumune relative degisir and son bit
# difference banded comparisons search the path can change. Bu because of:
#   - v2 each time -ffp-contract=off with derlenir (in the source protection var: with FMA
#     derlenirse FATAL + exit 4).
#   - kapi A, frozen source da -ffp-contract=off with derleyip v2 with compares.
#   - kapi A2, frozen source VARSAYILAN flagsla (wave the binary gibi)
#     derleyip dalgadaki binary with compares = "bu source o the binary's source mi?"
#
# Gates (in the JSON "time_s" excluding BIT-EQUAL comparison):
#   A  frozen source (fp-contract=off) == v2 (new flags CLOSED), --debug-effort EFF
#   A2 frozen source (varsayilan flags) == FROZEN_BIN (source kimligi)
#   B  v2, --v2 CLOSED, --iters IT: empty makine == CPU stres under
#   C  --v2 inline: two RUNS birbirine equal (determinizm)
#   D  --v2 batch == --v2 inline
#   E  --v2 batch-reverse == --v2 inline
#   G  v2 with FMA (varsayilan bayrak) derlenirse FATAL with exit 4 should emit (protection)
#   F  (bilgi) --v2 sonucu frozen-semantic from the result different must be
set -u
SRC="$1"; COMMON="$2"; PATCHF="$3"; INST="$4"
P="${P:-4}"; IT="${IT:-10}"; EFF="${EFF:-128}"
W="$(mktemp -d /tmp/v2gate.XXXXXX)"
echo "workdir: $W"
echo "g++: $(g++ --version | head -1)"
mkdir -p "$W/a/stack" "$W/a/gpu" "$W/b/stack" "$W/b/gpu" "$W/out"
cp "$SRC" "$W/a/stack/plp_stack_val.cpp"; cp "$COMMON" "$W/a/gpu/plp_common.hpp"
cp "$SRC" "$W/b/stack/plp_stack_v2.cpp";  cp "$COMMON" "$W/b/gpu/plp_common.hpp"
[ -n "${FROZEN_BIN:-}" ] && echo "FROZEN_BIN md5: $(md5sum "$FROZEN_BIN" | awk '{print $1}')"
echo "frozen source md5: $(md5sum "$SRC" | awk '{print $1}')  (patch 92884a3472f28b9d47fb9f716e8ec431 uzerine was written)"
( cd "$W/b" && patch -p1 --dry-run < "$PATCHF" >/dev/null && patch -p1 -s < "$PATCHF" ) \
  || { echo "ABORT: patch temiz cannot be applied (source different)."; exit 1; }
echo "v2 source md5: $(md5sum "$W/b/stack/plp_stack_v2.cpp" | awk '{print $1}')  (beklenen cd19265dd4debe6eef3bf050daba1814)"
g++ -O3 -std=c++17 -ffp-contract=off "$W/a/stack/plp_stack_val.cpp" -o "$W/frozen" || { echo "ABORT frozen(nofma) build"; exit 1; }
g++ -O3 -std=c++17 -ffp-contract=off "$W/b/stack/plp_stack_v2.cpp" -o "$W/v2" || { echo "ABORT v2 build"; exit 1; }
if [ -n "${FROZEN_BIN:-}" ]; then
  g++ -O3 -std=c++17 "$W/a/stack/plp_stack_val.cpp" -o "$W/frozen_def" || { echo "ABORT frozen(default) build"; exit 1; }
  echo "frozen source varsayilan-bayrak build md5: $(md5sum "$W/frozen_def" | awk '{print $1}')"
fi
g++ -O3 -std=c++17 "$W/b/stack/plp_stack_v2.cpp" -o "$W/v2_fma" || { echo "ABORT v2(fma) build"; exit 1; }

DEF="BR5_001:2:A BR7_003:2:B BR6_005:3:A BR5_017:4:B BR6_010:1:B BR7_020:4:A BR5_042:1:A BR7_064:3:B"
CASES="${CASES_STR:-$DEF}"

strip() { sed -E 's/"time_s": [0-9.e+-]+//' "$1" | md5sum | awk '{print $1}'; }
args() {   # $1 seed $2 cfg
  local X
  if [ "$2" = A ]; then X="--seq-rounds 40 --seq-seed $1"; else X="--val-phases 6"; fi
  echo "--tlimit 600 --json --scoring fsr-band --emit-band 0.03 --emit-m1-floor 1.3 --archive 500 --lns-rounds 200 --lns-k 6 --lns-seed $1 --rcl-seed $1 --rcl-theta 0.05 $X"
}
runone() {   # $1 tag $2 bin $3 inst $4.. extra
  local tag="$1" bin="$2" i="$3"; shift 3
  "$W/$bin" "$INST/$i.txt" "$@" > "$W/out/${tag}_$i.json" 2> "$W/out/${tag}_$i.err"
  [ -s "$W/out/${tag}_$i.json" ] || echo "EMPTY ${tag}_$i (err: $(tail -2 "$W/out/${tag}_$i.err" | tr '\n' ' '))"
}
case_main() {   # instance:seed:cfg
  IFS=: read -r i s c <<< "$1"
  A="$(args "$s" "$c")"
  runone fz   frozen "$i" $A --debug-effort "$EFF"
  runone v2fz v2     "$i" $A --debug-effort "$EFF"
  if [ -n "${FROZEN_BIN:-}" ]; then
    runone fzdef frozen_def "$i" $A --debug-effort "$EFF"
    "$FROZEN_BIN" "$INST/$i.txt" $A --debug-effort "$EFF" > "$W/out/fzbin_$i.json" 2> "$W/out/fzbin_$i.err"
  fi
  runone offit v2    "$i" $A --iters1 "$IT" --iters2 "$IT"
  runone inl1 v2     "$i" $A --iters1 "$IT" --iters2 "$IT" --v2
  runone inl2 v2     "$i" $A --iters1 "$IT" --iters2 "$IT" --v2
  runone bat  v2     "$i" $A --iters1 "$IT" --iters2 "$IT" --v2 --v2-eval batch
  runone rev  v2     "$i" $A --iters1 "$IT" --iters2 "$IT" --v2 --v2-eval batch-reverse
}
export -f case_main runone args strip; export W INST IT EFF FROZEN_BIN
printf '%s\n' $CASES | xargs -P "$P" -I{} bash -c 'case_main "$1"' _ {}

if [ "${SKIP_STRESS:-0}" != 1 ]; then
  NS=$(nproc); echo "kapi B: $NS cekirdek stres is starting"
  PIDS=""; for k in $(seq 1 "$NS"); do ( while :; do :; done ) & PIDS="$PIDS $!"; done
  for c in $CASES; do IFS=: read -r i s cf <<< "$c"; runone offst v2 "$i" $(args "$s" "$cf") --iters1 "$IT" --iters2 "$IT"; done
  kill $PIDS 2>/dev/null; wait $PIDS 2>/dev/null
fi

N=0; FAILS=0
chk() {   # gate name, tagX, tagY, instance
  local g="$1" x="$2" y="$3" i="$4" hx hy
  [ -s "$W/out/${x}_$i.json" ] && [ -s "$W/out/${y}_$i.json" ] || { echo "$g $i MISSING"; FAILS=$((FAILS+1)); return; }
  hx=$(strip "$W/out/${x}_$i.json"); hy=$(strip "$W/out/${y}_$i.json")
  N=$((N+1))
  if [ "$hx" = "$hy" ]; then echo "$g $i PASS"; else echo "$g $i FAIL ($x != $y)"; FAILS=$((FAILS+1)); fi
}
echo "=== RESULTS ==="
# G: FMA protection
"$W/v2_fma" "$INST/BR5_001.txt" --tlimit 1 --json > /dev/null 2> "$W/out/g.err"; GX=$?
N=$((N+1))
if [ "$GX" = 4 ] && grep -q "FATAL: built with FP contraction" "$W/out/g.err"; then echo "G protection PASS (with FMA build exit 4)";
else echo "G protection FAIL (exit=$GX; $(head -1 "$W/out/g.err"))"; FAILS=$((FAILS+1)); fi
for c in $CASES; do
  IFS=: read -r i s cf <<< "$c"
  chk A fz v2fz "$i"
  [ -n "${FROZEN_BIN:-}" ] && chk A2 fzdef fzbin "$i"
  [ "${SKIP_STRESS:-0}" != 1 ] && chk B offit offst "$i"
  chk C inl1 inl2 "$i"
  chk D inl1 bat "$i"
  chk E inl1 rev "$i"
  if [ -s "$W/out/offit_$i.json" ] && [ -s "$W/out/inl1_$i.json" ]; then
    if [ "$(strip "$W/out/offit_$i.json")" != "$(strip "$W/out/inl1_$i.json")" ]; then echo "F $i OK (v2 sonucu frozen-from semantics different)"; else echo "F $i UYARI (v2 == frozen-semantic; RNG ineffective mi?)"; fi
  fi
  printf '  bilgi %s: frozen-sem %s | v2 %s\n' "$i" "$(grep -o 'fill=[0-9.]*%' "$W/out/offit_$i.err" | head -1)" "$(grep -o 'fill=[0-9.]*%' "$W/out/inl1_$i.err" | head -1)"
done
echo "TOTAL: $N comparison, $FAILS FAIL"
[ "$FAILS" = 0 ] && echo "KAPI V2-PART1: PASS" || echo "KAPI V2-PART1: FAIL (do not use; first FAIL satirini raporla)"
