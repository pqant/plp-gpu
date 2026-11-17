#!/usr/bin/env bash
# cp-168 program K fill+m1 double-first pilot (FILLM1_BRIEF.md): w1
# escalation beyond the tested ceiling (40) x band widening (0.010 -> 0.015
# -> 0.020) on the J2 selection form. BR1 #001-025 (25 instances), device-12
# lockstep, 300 s, eps 0.1, md5-locked v6 binary. Selection form fixed at S1
# flags (w2 200, diag, lock-s/l 1) + eps scope + guide-rows 8; ONLY w1 and
# band vary per the pre-registered arm table. Arms run sequentially. Flags
# passed explicitly (no env-flag bleed).
set -u
BASE="$HOME/$WORKSPACE/plp-full"
BIN="$BASE/gpu_v6/plp_gpu_cuda_v6"
MD5_EXPECT="$(cat "$BASE/gpu_v6/md5.txt")"
MD5_WANT=3d1cc466ac9a4a541a8323952ffdf85d
TIME="${TIME:-300}"
POOL="${POOL:-16}"
LOG="$BASE/logs/k_pilot_v6.log"

md5_now() { md5sum "$BIN" | awk '{print $1}'; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ] || [ "$M" != "$MD5_WANT" ]; then
  log "ABORT md5 mismatch $M (file $MD5_EXPECT want $MD5_WANT)"; exit 1
fi
log "md5 pre-lock OK $M"

: > /tmp/pilot25_k.list
for n in $(seq -w 1 25); do
  f="$BASE/instances/BR1_0$n.txt"
  [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
  echo "$f" >> /tmp/pilot25_k.list
done
N=$(wc -l < /tmp/pilot25_k.list)
log "pilot set: $N files (expect 25)"
if [ "$N" != "25" ]; then log "ABORT pilot set wrong size"; exit 1; fi

run_one() { # $1=file $2=dir $3=guide_rows $4=band $5=w1 $6=w2
  local f="$1" dir="$2" gr_="$3" b_="$4" w1_="$5" w2_="$6" name out
  name="$(basename "$f" .txt)"
  out="$dir/$name.json"
  [ -s "$out" ] && return 0
  if "$BIN" "$f" --seed 0 --time "$TIME" --eps 0.1 --theta 0.9 --order volume \
       --device 12 --stab-w1 "$w1_" --stab-w2 "$w2_" --stab-band "$b_" --stab-diag \
       --lock-s 1 --lock-l 1 --guide-rows "$gr_" --guide-scope eps \
       --json > "$out" 2>>"$LOG"; then
    return 0
  fi
  log "FAIL device-mode $name arm -> per-seed fallback"
  rm -f "$out"
  local s
  for s in $(seq 0 11); do
    local so="$dir/${name}_s${s}.json"
    [ -s "$so" ] && continue
    "$BIN" "$f" --seed "$s" --time "$TIME" --eps 0.1 --theta 0.9 --order volume \
      --stab-w1 "$w1_" --stab-w2 "$w2_" --stab-band "$b_" --stab-diag \
      --lock-s 1 --lock-l 1 --guide-rows "$gr_" --guide-scope eps \
      --json > "$so" 2>>"$LOG" || log "FAIL fallback $name seed $s"
  done
}
export BIN TIME LOG
export -f run_one

run_arm() { # $1=name $2=guide_rows $3=band $4=w1 $5=w2
  local arm="$1" gr_="$2" b_="$3" w1_="$4" w2_="$5"
  local dir="$BASE/results_guide/$arm"
  mkdir -p "$dir"
  log "=== K arm $arm (rows=$gr_ band=$b_ w1=$w1_ w2=$w2_) start (pool=$POOL) ==="
  # shellcheck disable=SC2016
  xargs -a /tmp/pilot25_k.list -P "$POOL" -I{} bash -c \
    'run_one "$1" "$2" "$3" "$4" "$5" "$6"' _ {} "$dir" "$gr_" "$b_" "$w1_" "$w2_" 2>>"$LOG" || log "xargs rc $?"
  local done_cnt
  done_cnt=$(find "$dir" -name '*.json' -size +1c | wc -l)
  log "K arm $arm done: $done_cnt result files under $dir"
}

run_arm K1_r8_b015_w1_80   8  0.015 80  200
run_arm K2_r8_b015_w1_160  8  0.015 160 200
run_arm K3_r8_b020_w1_80   8  0.020 80  200
run_arm K4_r8_b020_w1_160  8  0.020 160 200

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK -- RETUNE_PILOT_COMPLETE"
