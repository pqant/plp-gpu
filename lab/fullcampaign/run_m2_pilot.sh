#!/usr/bin/env bash
# cp-163 m2-push pilot (M2_BRIEF.md): lateral hooks at the eps=0.1 operating
# point on BR1 #001-025 (25 instances), device-12 lockstep, 300 s, md5-locked
# v4 binary (the only build with w2+lock+tau). Arms run sequentially.
set -u
BASE="$HOME/$WORKSPACE/plp-full"
BIN="$BASE/gpu_v4/plp_gpu_cuda_v4"
MD5_EXPECT="$(cat "$BASE/gpu_v4/md5.txt")"
TIME="${TIME:-300}"
POOL="${POOL:-16}"
LOG="$BASE/logs/m2_pilot.log"

md5_now() { md5sum "$BIN" | awk '{print $1}'; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 mismatch $M != $MD5_EXPECT"; exit 1; fi
log "md5 pre-lock OK $M"

: > /tmp/pilot25_m2.list
for n in $(seq -w 1 25); do
  f="$BASE/instances/BR1_0$n.txt"
  [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
  echo "$f" >> /tmp/pilot25_m2.list
done
N=$(wc -l < /tmp/pilot25_m2.list)
log "pilot set: $N files (expect 25)"
if [ "$N" != "25" ]; then log "ABORT pilot set wrong size"; exit 1; fi

run_one() { # $1=file $2=dir $3=eps $4=w2 $5=lockl
  local f="$1" dir="$2" e_="$3" w2_="$4" ll_="$5" name out extra=""
  [ "$ll_" != "0" ] && extra="--lock-s 0 --lock-l $ll_"
  name="$(basename "$f" .txt)"
  out="$dir/$name.json"
  [ -s "$out" ] && return 0
  if "$BIN" "$f" --seed 0 --time "$TIME" --eps "$e_" --theta 0.9 --order volume \
       --device 12 --stab-w1 4 --stab-diag --stab-w2 "$w2_" $extra \
       --json > "$out" 2>>"$LOG"; then
    return 0
  fi
  log "FAIL device-mode $name arm -> per-seed fallback"
  rm -f "$out"
  local s
  for s in $(seq 0 11); do
    local so="$dir/${name}_s${s}.json"
    [ -s "$so" ] && continue
    "$BIN" "$f" --seed "$s" --time "$TIME" --eps "$e_" --theta 0.9 --order volume \
      --stab-w1 4 --stab-diag --stab-w2 "$w2_" $extra --json > "$so" 2>>"$LOG" \
      || log "FAIL fallback $name seed $s"
  done
}
export BIN TIME LOG
export -f run_one

run_arm() { # $1=name $2=eps $3=w2 $4=lockl
  local arm="$1" e_="$2" w2_="$3" ll_="$4"
  local dir="$BASE/results_m2/$arm"
  mkdir -p "$dir"
  log "=== m2 arm $arm (eps=$e_ w2=$w2_ lockl=$ll_) start (pool=$POOL) ==="
  # shellcheck disable=SC2016
  xargs -a /tmp/pilot25_m2.list -P "$POOL" -I{} bash -c \
    'run_one "$1" "$2" "$3" "$4" "$5"' _ {} "$dir" "$e_" "$w2_" "$ll_" 2>>"$LOG" || log "xargs rc $?"
  local done_cnt
  done_cnt=$(find "$dir" -name '*.json' -size +1c | wc -l)
  log "m2 arm $arm done: $done_cnt result files under $dir"
}

run_arm D1_w2_4      0.1 4 0
run_arm D2_w2_8      0.1 8 0
run_arm D3_eps02_ll1 0.2 4 1

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK -- M2_PILOT_COMPLETE"
