#!/usr/bin/env bash
# cp-164 pool-M2 probe (POOLPROBE_BRIEF.md): pool-min-m2 instrument on the
# md5-locked v4 binary. BR1 #001-025, device-12 lockstep, 300 s, eps 0.1.
# P0_vol = max-volume reference (w1=0 w2=0); P1_minm2 = pool-min-m2 selection
# (w1=0 w2=5000, dominance argument in the brief). Arms run sequentially.
set -u
BASE="$HOME/$WORKSPACE/plp-full"
BIN="$BASE/gpu_v4/plp_gpu_cuda_v4"
MD5_EXPECT="$(cat "$BASE/gpu_v4/md5.txt")"
TIME="${TIME:-300}"
POOL="${POOL:-16}"
LOG="$BASE/logs/poolprobe.log"

md5_now() { md5sum "$BIN" | awk '{print $1}'; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 mismatch $M != $MD5_EXPECT"; exit 1; fi
log "md5 pre-lock OK $M"

: > /tmp/poolprobe25.list
for n in $(seq -w 1 25); do
  f="$BASE/instances/BR1_0$n.txt"
  [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
  echo "$f" >> /tmp/poolprobe25.list
done
N=$(wc -l < /tmp/poolprobe25.list)
log "probe set: $N files (expect 25)"
if [ "$N" != "25" ]; then log "ABORT probe set wrong size"; exit 1; fi

run_one() { # $1=file $2=dir $3=eps $4=w1 $5=w2
  local f="$1" dir="$2" e_="$3" w1_="$4" w2_="$5" name out
  name="$(basename "$f" .txt)"
  out="$dir/$name.json"
  [ -s "$out" ] && return 0
  if "$BIN" "$f" --seed 0 --time "$TIME" --eps "$e_" --theta 0.9 --order volume \
       --device 12 --stab-w1 "$w1_" --stab-w2 "$w2_" --stab-diag \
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
      --stab-w1 "$w1_" --stab-w2 "$w2_" --stab-diag --json > "$so" 2>>"$LOG" \
      || log "FAIL fallback $name seed $s"
  done
}
export BIN TIME LOG
export -f run_one

run_arm() { # $1=name $2=eps $3=w1 $4=w2
  local arm="$1" e_="$2" w1_="$3" w2_="$4"
  local dir="$BASE/results_poolprobe/$arm"
  mkdir -p "$dir"
  log "=== poolprobe arm $arm (eps=$e_ w1=$w1_ w2=$w2_) start (pool=$POOL) ==="
  # shellcheck disable=SC2016
  xargs -a /tmp/poolprobe25.list -P "$POOL" -I{} bash -c \
    'run_one "$1" "$2" "$3" "$4" "$5"' _ {} "$dir" "$e_" "$w1_" "$w2_" 2>>"$LOG" || log "xargs rc $?"
  local done_cnt
  done_cnt=$(find "$dir" -name '*.json' -size +1c | wc -l)
  log "poolprobe arm $arm done: $done_cnt result files under $dir"
}

run_arm P0_vol    0.1 0 0
run_arm P1_minm2  0.1 0 5000

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK -- POOLPROBE_COMPLETE"
