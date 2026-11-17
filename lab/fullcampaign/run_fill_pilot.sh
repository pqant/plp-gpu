#!/usr/bin/env bash
# cp-163 fill-rate pilot (FILL_BRIEF.md): three single-knob arms off the w4
# base config on the 75-instance pilot set (BR1/2/3 #001-025), device-12
# lockstep, 300 s, order volume, seed 0 + 12 rows, md5-locked v3 binary.
# Arms run sequentially: A eps=0.1, B stab-w1 0, C theta=0.5. Resumable.
set -u
BASE="$HOME/$WORKSPACE/plp-full"
BIN="$BASE/gpu_v3/plp_gpu_cuda_v3"
MD5_EXPECT="$(cat "$BASE/gpu_v3/md5.txt")"
TIME="${TIME:-300}"
POOL="${POOL:-16}"
LOG="$BASE/logs/fill_pilot.log"

md5_now() { md5sum "$BIN" | awk '{print $1}'; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 mismatch $M != $MD5_EXPECT"; exit 1; fi
log "md5 pre-lock OK $M"

ls "$BASE"/instances/BR{1,2,3}_*.txt | grep -E '_0(0[1-9]|1[0-9]|2[0-5])\.txt$' > /tmp/pilot75_fill.list
N=$(wc -l < /tmp/pilot75_fill.list)
log "pilot set: $N files (expect 75)"
if [ "$N" != "75" ]; then log "ABORT pilot set wrong size"; exit 1; fi

run_one() { # $1=file $2=dir $3=eps $4=w1 $5=theta
  local f="$1" dir="$2" e_="$3" w_="$4" t_="$5" name out
  name="$(basename "$f" .txt)"
  out="$dir/$name.json"
  [ -s "$out" ] && return 0
  if "$BIN" "$f" --seed 0 --time "$TIME" --eps "$e_" --theta "$t_" --order volume \
       --device 12 --stab-w1 "$w_" --stab-diag --json > "$out" 2>>"$LOG"; then
    return 0
  fi
  log "FAIL device-mode $name arm -> per-seed fallback"
  rm -f "$out"
  local s
  for s in $(seq 0 11); do
    local so="$dir/${name}_s${s}.json"
    [ -s "$so" ] && continue
    "$BIN" "$f" --seed "$s" --time "$TIME" --eps "$e_" --theta "$t_" --order volume \
      --stab-w1 "$w_" --stab-diag --json > "$so" 2>>"$LOG" \
      || log "FAIL fallback $name seed $s"
  done
}
export BIN TIME LOG
export -f run_one

run_arm() { # $1=arm-name $2=eps $3=w1 $4=theta
  local arm="$1" e_="$2" w_="$3" t_="$4"
  local dir="$BASE/results_fill/$arm"
  mkdir -p "$dir"
  log "=== fill arm $arm (eps=$e_ w1=$w_ theta=$t_) start (pool=$POOL) ==="
  # shellcheck disable=SC2016
  xargs -a /tmp/pilot75_fill.list -P "$POOL" -I{} bash -c \
    'run_one "$1" "$2" "$3" "$4" "$5"' _ {} "$dir" "$e_" "$w_" "$t_" 2>>"$LOG" || log "xargs rc $?"
  local done_cnt
  done_cnt=$(find "$dir" -name '*.json' -size +1c | wc -l)
  log "fill arm $arm done: $done_cnt result files under $dir"
}

run_arm A_eps01   0.1 4 0.9
run_arm B_w1_0    0.3 0 0.9
run_arm C_theta05 0.3 4 0.5

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK -- FILL_PILOT_COMPLETE"
