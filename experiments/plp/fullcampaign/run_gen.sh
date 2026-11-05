#!/usr/bin/env bash
# cp-169 program GEN: L1/K2 config generalization on BR2-BR7 (GEN_BRIEF.md).
# Byte-exact L1 config (RECAMP_BRIEF winner): eps 0.1, device-12 lockstep,
# 300 s, md5-locked v6 binary, S1 selection form (w2 200, diag, lock-s/l 1)
# + guide-rows 8 + guide-scope eps, w1 160, band 0.015. Six arms L1_gen_BR2..7.
# Flags passed explicitly (no env-flag bleed).
set -u
BASE="$HOME/$WORKSPACE/plp-full"
BIN="$BASE/gpu_v6/plp_gpu_cuda_v6"
MD5_EXPECT="$(cat "$BASE/gpu_v6/md5.txt")"
MD5_WANT=3d1cc466ac9a4a541a8323952ffdf85d
TIME="${TIME:-300}"
POOL="${POOL:-16}"
LOG="$BASE/logs/gen_recamp.log"

md5_now() { md5sum "$BIN" | awk '{print $1}'; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ] || [ "$M" != "$MD5_WANT" ]; then
  log "ABORT md5 mismatch $M (file $MD5_EXPECT want $MD5_WANT)"; exit 1
fi
log "md5 pre-lock OK $M"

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

run_arm() { # $1=name $2=list_file $3=guide_rows $4=band $5=w1 $6=w2
  local arm="$1" list="$2" gr_="$3" b_="$4" w1_="$5" w2_="$6"
  local dir="$BASE/results_guide/$arm"
  mkdir -p "$dir"
  log "=== GEN arm $arm (rows=$gr_ band=$b_ w1=$w1_ w2=$w2_) start (pool=$POOL) ==="
  # shellcheck disable=SC2016
  xargs -a "$list" -P "$POOL" -I{} bash -c \
    'run_one "$1" "$2" "$3" "$4" "$5" "$6"' _ {} "$dir" "$gr_" "$b_" "$w1_" "$w2_" 2>>"$LOG" || log "xargs rc $?"
  local done_cnt
  done_cnt=$(find "$dir" -name '*.json' -size +1c | wc -l)
  log "GEN arm $arm done: $done_cnt result files under $dir"
}

for CLS in BR2 BR3 BR4 BR5 BR6 BR7; do
  LIST="/tmp/gen_${CLS}.list"
  : > "$LIST"
  for n in $(seq -w 1 100); do
    f="$BASE/instances/${CLS}_$n.txt"
    [ -s "$f" ] || { log "ABORT missing $f"; exit 1; }
    echo "$f" >> "$LIST"
  done
  N=$(wc -l < "$LIST")
  log "$CLS set: $N files (expect 100)"
  if [ "$N" != "100" ]; then log "ABORT $CLS set wrong size"; exit 1; fi
  run_arm "L1_gen_$CLS" "$LIST" 8 0.015 160 200
done

M="$(md5_now)"
if [ "$M" != "$MD5_EXPECT" ]; then log "ABORT md5 post mismatch $M"; exit 1; fi
log "md5 post-lock OK -- GEN_COMPLETE"
